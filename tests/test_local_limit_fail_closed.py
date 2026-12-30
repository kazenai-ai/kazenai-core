"""A local limit works without an account, and holds when a cost or a check is missing.

Runs the official OpenAI and Anthropic SDKs against mock transports: no network, no
Agent FinOps.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
from pathlib import Path

import httpx
import pytest

from kazenai import BudgetExceeded, SharedBudget, monitor
from kazenai.enforcement import (
    BudgetUnavailable,
    Enforcement,
    RateLimitExceeded,
    StreamCutoffError,
    UnsupportedModeError,
)
from kazenai.provider_errors import is_request_never_sent, unreported_attempts
from kazenai.spine.guard import reserve_budget

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")

monitor_module = sys.modules["kazenai.monitor"]  # `kazenai.monitor` is also the function

TRIES = 30
LIMIT = 0.05
PROVIDERS = ["openai", "anthropic"]
MODELS = {"openai": "gpt-4o", "anthropic": "claude-haiku-4-5"}


@pytest.fixture(autouse=True)
def _no_finops(monkeypatch):
    """What a new user has: no KAZENAI_* setting that points at Agent FinOps."""
    import os

    for name in list(os.environ):
        if name in monitor_module._SHARED_LIMIT_ENV or name.startswith("KAZENAI_FINOPS_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(monitor_module, "_LOCAL_LIMIT_NOTICE", threading.Lock())
    # The SDKs wait half a second or more before a retry.
    for sdk in (openai, anthropic):
        monkeypatch.setattr(sdk._base_client.BaseClient, "_calculate_retry_timeout", lambda *a, **k: 0)


# --- mock providers ----------------------------------------------------------


def _openai_body(usage: bool) -> dict:
    body = {
        "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4o",
        "service_tier": "default",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    return body


def _sse(events: list) -> bytes:
    out = []
    for event in events:
        if isinstance(event, dict) and "type" in event:
            out.append(f"event: {event['type']}\n")
        out.append(f"data: {event if isinstance(event, str) else json.dumps(event)}\n\n")
    return "".join(out).encode()


def _openai_stream(usage: bool) -> bytes:
    chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o",
             "service_tier": "default"}
    events: list = [
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}]}
        for _ in range(3)
    ]
    events.append({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    if usage:
        events.append({**chunk, "choices": [], "usage": _openai_body(True)["usage"]})
    return _sse([*events, "[DONE]"])


def _anthropic_body(usage: bool) -> dict:
    body = {
        "id": "m", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
        "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn", "stop_sequence": None,
    }
    if usage:
        body["usage"] = {"input_tokens": 10, "output_tokens": 5, "service_tier": "standard"}
    return body


def _anthropic_stream(usage: bool) -> bytes:
    message = {**_anthropic_body(True), "content": [], "stop_reason": None}
    events = [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
    ]
    if usage:
        events.append({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                       "usage": {"output_tokens": 5}})
        events.append({"type": "message_stop"})
    return _sse(events)


class Provider:
    """A monitored official client whose transport answers with ``behave``.

    A comma-separated ``behave`` answers each request in turn, with SDK retries on.
    """

    def __init__(self, provider: str, behave: str, *, use_async: bool = False, **monitor_kwargs) -> None:
        self.provider, self.script, self.use_async = provider, behave.split(","), use_async
        self.requests = 0
        sdk = openai if provider == "openai" else anthropic
        name = ("Async" if use_async else "") + ("OpenAI" if provider == "openai" else "Anthropic")
        transport = httpx.MockTransport(self._async_answer if use_async else self._answer)
        http = httpx.AsyncClient(transport=transport) if use_async else httpx.Client(transport=transport)
        if "budget" not in monitor_kwargs:
            monitor_kwargs.setdefault("max_budget_usd", LIMIT)
        self.client = monitor(
            getattr(sdk, name)(api_key="t", base_url=f"https://{provider}.test/v1", max_retries=len(self.script) - 1,
                               http_client=http),
            soft_pause_pct=100,
            loop_guard="off",
            **monitor_kwargs,
        )

    @property
    def behave(self) -> str:
        return self.script[min(max(self.requests, 1), len(self.script)) - 1]

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        streaming = bool(json.loads(request.content).get("stream"))
        if self.behave == "read_timeout":
            raise httpx.ReadTimeout("read timeout", request=request)
        if self.behave == "connect_error":
            raise httpx.ConnectError("refused", request=request)
        if self.behave.isdigit():
            return httpx.Response(int(self.behave), json={"error": {"message": "no", "type": "x"}}, request=request)
        usage = self.behave == "ok"
        if streaming:
            content = _openai_stream(usage) if self.provider == "openai" else _anthropic_stream(usage)
            return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"}, request=request)
        body = _openai_body(usage) if self.provider == "openai" else _anthropic_body(usage)
        return httpx.Response(200, json=body, request=request)

    async def _async_answer(self, request: httpx.Request) -> httpx.Response:
        if self.script[min(self.requests, len(self.script) - 1)] == "hang":
            self.requests += 1
            await asyncio.sleep(30)
        return self._answer(request)

    @property
    def _surface(self):
        return self.client.chat.completions if self.provider == "openai" else self.client.messages

    extra: dict = {}

    def _kwargs(self) -> dict:
        return {"model": MODELS[self.provider], "max_tokens": 1000,
                "messages": [{"role": "user", "content": "hello"}], **self.extra}

    def call(self, how: str = "plain") -> None:
        if self.use_async:
            asyncio.run(self._acall(how))
        elif how == "plain":
            self._surface.create(**self._kwargs())
        elif how == "stream":
            list(self._surface.create(**self._kwargs(), stream=True))
        elif how == "abandoned":
            stream = self._surface.create(**self._kwargs(), stream=True)
            next(iter(stream))
            stream.close()
        elif how == "manager":
            with self._surface.stream(**self._kwargs()) as stream:
                for _ in stream:
                    pass

    async def _acall(self, how: str) -> None:
        if how == "plain":
            await self._surface.create(**self._kwargs())
        elif how == "cancelled":
            await asyncio.wait_for(self._surface.create(**self._kwargs()), timeout=0.02)
        elif how == "stream":
            async for _ in await self._surface.create(**self._kwargs(), stream=True):
                pass
        elif how == "abandoned":
            stream = await self._surface.create(**self._kwargs(), stream=True)
            async for _ in stream:
                break
            await stream.close()
        elif how == "manager":
            async with self._surface.stream(**self._kwargs()) as stream:
                async for _ in stream:
                    pass

    @property
    def snapshot(self) -> dict:
        return self.client._kazenai_enforcement.snapshot()

    def hold(self) -> float:
        """What one of these calls holds, read from an identical call that is refused."""
        enforcement = Enforcement(max_cost_usd=0.0)
        probe = Provider(self.provider, "ok", use_async=self.use_async, budget=_budget(enforcement))
        with pytest.raises(BudgetExceeded) as info:
            probe.call()
        assert probe.requests == 0
        found = re.search(r"total=([\d.]+)", str(info.value))
        assert found
        return float(found[1])


def _budget(enforcement: Enforcement) -> SharedBudget:
    budget = SharedBudget(0.0)
    budget._enforcement = enforcement
    return budget


def _spend(provider: Provider, how: str) -> str:
    """Repeat a call until the limit refuses it. Returns the refusal."""
    for _ in range(TRIES):
        try:
            provider.call(how)
        except BudgetExceeded as exc:
            return str(exc)
        except (openai.APIError, anthropic.APIError, asyncio.TimeoutError):
            pass
    return ""


# --- 1. no account -----------------------------------------------------------


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("how", ["plain", "stream", "manager"])
def test_a_local_limit_needs_no_account(provider, use_async, how):
    p = Provider(provider, "ok", use_async=use_async)
    p.call(how)
    assert p.requests == 1
    assert 0 < p.snapshot["cumulative_cost_usd"] < LIMIT
    assert p.snapshot["pending_projected_usd"] == 0
    assert p.snapshot["unknown_cost_usd"] == 0


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_local_limit_refuses_before_the_provider(provider, use_async):
    p = Provider(provider, "ok", use_async=use_async, max_budget_usd=0.000001)
    with pytest.raises(BudgetExceeded):
        p.call()
    assert p.requests == 0


def test_shared_budget_needs_no_account_and_is_shared():
    budget = SharedBudget(LIMIT)
    a, b = Provider("openai", "ok", budget=budget), Provider("anthropic", "ok", budget=budget)
    a.call()
    first = budget.spent_usd
    b.call()
    assert 0 < first < budget.spent_usd


def test_readme_quick_start_runs_as_written(monkeypatch):
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    code = readme.split("## Quick start", 1)[1].split("```python", 1)[1].split("```", 1)[0]
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_openai_body(True), request=request)

    real = openai.OpenAI
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: real(
        api_key="t", http_client=httpx.Client(transport=httpx.MockTransport(answer)), **kw))
    monkeypatch.delenv("KAZENAI_TIER_MISMATCH_MULTIPLIER", raising=False)
    exec(compile(code, "README quick start", "exec"), {})
    assert len(requests) == 1


@pytest.mark.parametrize("env", [
    {"KAZENAI_FINOPS_API_KEY": "k"},  # a key, but the URL was forgotten
    {"KAZENAI_FINOPS_URL": ""},  # the URL variable arrived empty
    {"KAZENAI_API_KEY": "k"},
    {"KAZENAI_ENFORCEMENT_MODE": "fail_closed"},
    {"KAZENAI_CONTROL_PROFILE": "control"},
    {"KAZENAI_DEPLOYMENT_MODE": "production"},
    {"KAZENAI_DEPLOYMENT_MODE": "staging"},
    {"KAZENAI_ENV": "saas"},
])
@pytest.mark.parametrize("use_async", [False, True])
def test_a_half_configured_finops_is_still_refused(monkeypatch, env, use_async):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    p = Provider("openai", "ok", use_async=use_async)
    with pytest.raises(BudgetUnavailable, match="KAZENAI_FINOPS_URL"):
        p.call()
    assert p.requests == 0
    assert p.snapshot["pending_projected_usd"] == 0


@pytest.mark.parametrize("use_async", [False, True])
def test_no_limit_at_all_is_still_refused(use_async):
    p = Provider("openai", "ok", use_async=use_async, max_budget_usd=None)
    with pytest.raises(BudgetUnavailable, match="max_budget_usd"):
        p.call()
    assert p.requests == 0


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_per_customer_limits_are_not_replaced_by_a_local_one(provider, use_async):
    p = Provider(provider, "ok", use_async=use_async, require_customer_id=True, business_subject_ref="cust_1")
    for how in ("plain", "manager"):
        with pytest.raises(BudgetUnavailable):
            p.call(how)
    assert p.requests == 0


def test_the_local_only_notice_is_logged_once_across_threads(monkeypatch):
    seen: list[str] = []

    class Log:
        def warning(self, message, *args):
            seen.append(message)

        info = exception = error = debug = lambda self, *a, **k: None

    monkeypatch.setattr(monitor_module, "_monitor_log", lambda: Log())
    enforcement, start = Enforcement(max_cost_usd=1.0), threading.Barrier(8)

    def check() -> None:
        start.wait()
        assert monitor_module._local_limit_only(enforcement, require_customer_id=False)

    threads = [threading.Thread(target=check) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len([m for m in seen if "local_limit_only" in m]) == 1


# --- 2. the check itself fails -----------------------------------------------


def _break(enforcement: Enforcement) -> None:
    def boom(now: float) -> None:
        raise RuntimeError("internal fault")

    enforcement._prune_locked = boom  # type: ignore[method-assign]


@pytest.mark.parametrize("kwargs", [{"max_cost_usd": 1.0}, {"calls_per_minute": 5}])
def test_a_failed_check_refuses_the_call(kwargs):
    e = Enforcement(**kwargs)
    _break(e)
    with pytest.raises(BudgetUnavailable, match="RuntimeError") as info:
        e.check_local(projected_cost_usd=5.0)
    assert isinstance(info.value.__cause__, RuntimeError)


def test_a_failed_check_without_a_limit_still_passes():
    e = Enforcement()
    _break(e)
    assert e.check_local(projected_cost_usd=5.0) == 0.0


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_failed_check_never_reaches_the_provider(provider, use_async):
    p = Provider(provider, "ok", use_async=use_async)
    _break(p.client._kazenai_enforcement)
    with pytest.raises(BudgetUnavailable):
        p.call()
    assert p.requests == 0


# --- 3. unknown costs --------------------------------------------------------

UNKNOWN = [
    ("no_usage", "plain"),
    ("no_usage", "stream"),
    ("no_usage", "manager"),
    ("ok", "abandoned"),
    ("read_timeout", "plain"),
    ("read_timeout", "stream"),
    ("read_timeout", "manager"),
    ("500", "plain"),
]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("behave,how", UNKNOWN)
def test_an_unknown_cost_counts_at_its_hold(provider, use_async, behave, how):
    p = Provider(provider, behave, use_async=use_async)
    refusal = _spend(p, how)
    allowed = int(LIMIT / p.hold())
    assert 0 < allowed < TRIES
    assert p.requests == allowed
    assert "cost is unknown" in refusal
    assert p.snapshot["cumulative_cost_usd"] <= LIMIT
    assert p.snapshot["unknown_cost_usd"] == pytest.approx(p.snapshot["cumulative_cost_usd"])
    assert p.snapshot["pending_projected_usd"] == pytest.approx(0)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_cancelled_call_counts_at_its_hold(provider):
    p = Provider(provider, "hang", use_async=True)
    refusal = _spend(p, "cancelled")
    assert p.requests == int(LIMIT / p.hold())
    assert "cost is unknown" in refusal


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("how", ["plain", "stream", "manager"])
@pytest.mark.parametrize("behave", ["401", "404", "429", "connect_error"])
def test_a_call_that_cannot_have_cost_anything_is_free(provider, use_async, how, behave):
    p = Provider(provider, behave, use_async=use_async)
    assert _spend(p, how) == ""
    assert p.requests == TRIES
    assert p.snapshot["cumulative_cost_usd"] == 0
    assert p.snapshot["pending_projected_usd"] == pytest.approx(0)


@pytest.mark.parametrize("behave,known", [("ok", True), ("no_usage", False)])
def test_anthropic_text_stream_that_ends_early_is_not_a_final_cost(behave, known):
    p = Provider("anthropic", behave)
    with p.client.messages.stream(**p._kwargs()) as stream:
        assert "".join(stream.text_stream) == "hi"
    assert (p.snapshot["unknown_cost_usd"] == 0) is known
    assert p.snapshot["cumulative_cost_usd"] > 0


HOWS = ["plain", "stream", "manager"]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("extra", [{"not_a_real_arg": 1}, {"extra_headers": {"x-bad": object()}}])
def test_a_call_that_fails_before_sending_is_free(provider, use_async, how, extra):
    p = Provider(provider, "ok", use_async=use_async)
    p.extra = extra
    with pytest.raises((TypeError, AttributeError)):
        p.call(how)
    assert p.requests == 0
    assert p.snapshot["cumulative_cost_usd"] == 0
    assert p.snapshot["pending_projected_usd"] == pytest.approx(0)
    p.extra = {}
    p.call(how)
    assert p.requests == 1


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("script,unknown", [
    ("read_timeout,connect_error", 1),
    ("read_timeout,429", 1),
    ("read_timeout,read_timeout", 2),
    ("500,read_timeout,connect_error", 2),
    ("connect_error,connect_error", 0),
    ("429,429", 0),
    ("read_timeout,ok", 1),
    ("500,ok", 1),
    ("429,ok", 0),
    ("connect_error,ok", 0),
    ("read_timeout,no_usage", 2),
])
def test_every_attempt_that_may_have_billed_counts(provider, use_async, how, script, unknown):
    p = Provider(provider, script, use_async=use_async, max_budget_usd=1.0)
    try:
        p.call(how)
    except (openai.APIError, anthropic.APIError):
        assert not script.endswith(("ok", "no_usage"))
    assert p.requests == len(p.script)
    snap = p.snapshot
    assert snap["unknown_cost_usd"] == pytest.approx(unknown * p.hold(), rel=0.01)
    reported = snap["cumulative_cost_usd"] - snap["unknown_cost_usd"]
    assert (reported > 1e-9) is script.endswith("ok")
    assert snap["pending_projected_usd"] == pytest.approx(0)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_call_cancelled_during_a_retry_counts_both_attempts(provider):
    p = Provider(provider, "read_timeout,hang", use_async=True, max_budget_usd=1.0)
    with pytest.raises(asyncio.TimeoutError):
        p.call("cancelled")
    assert p.requests == 2
    assert p.snapshot["unknown_cost_usd"] == pytest.approx(2 * p.hold(), rel=0.01)


def test_a_replaced_dispatch_gate_does_not_make_calls_free():
    # A second monitor() takes over the client's transport, so the first one's gate
    # sees no request. That must not read as "nothing was sent".
    p = Provider("openai", "read_timeout", max_budget_usd=1.0)
    first = p.client._kazenai_enforcement
    monitor(p.client, max_budget_usd=1.0, soft_pause_pct=100, loop_guard="off")
    second = p.client._kazenai_enforcement
    assert first is not second
    with pytest.raises(openai.APITimeoutError):
        p.call()
    assert p.requests == 1
    for enforcement in (first, second):
        assert enforcement.snapshot()["unknown_cost_usd"] == pytest.approx(p.hold(), rel=0.01)


def test_unknown_attempts_are_charged_on_top_of_a_known_cost():
    e = Enforcement(max_cost_usd=1.0)
    e.record_call(cost_usd=0.05, released_projection=e.check_local(projected_cost_usd=0.2), unknown_attempts=2)
    snap = e.snapshot()
    assert snap["cumulative_cost_usd"] == pytest.approx(0.45)
    assert snap["unknown_cost_usd"] == pytest.approx(0.4)
    e.record_call(cost_usd=None, released_projection=e.check_local(projected_cost_usd=0.2), unknown_attempts=0)
    assert e.snapshot()["cumulative_cost_usd"] == pytest.approx(0.45)


def test_known_costs_after_an_unknown_one_still_count():
    e = Enforcement(max_cost_usd=1.0)
    e.record_call(cost_usd=None, released_projection=e.check_local(projected_cost_usd=0.4))
    e.record_call(cost_usd=0.1, released_projection=e.check_local(projected_cost_usd=0.3))
    snap = e.snapshot()
    assert snap["cumulative_cost_usd"] == pytest.approx(0.5)
    assert snap["unknown_cost_usd"] == pytest.approx(0.4)
    assert e.remaining_budget_usd() == pytest.approx(0.5)


def test_an_unknown_cost_past_the_limit_cuts_an_enforced_run():
    e = Enforcement(max_cost_usd=1.0)
    e.record_call(cost_usd=0.9)
    with pytest.raises(StreamCutoffError):
        e.record_call(cost_usd=None, enforce=True, released_projection=0.2)


def test_without_a_spending_limit_the_total_is_only_reported_cost():
    e = Enforcement(calls_per_minute=1)
    e.record_call(cost_usd=None, released_projection=e.check_local(projected_cost_usd=0.4))
    assert e.snapshot()["cumulative_cost_usd"] == 0
    with pytest.raises(RateLimitExceeded):
        e.check_local()


# --- classification ----------------------------------------------------------


def _wrapped(cause: BaseException) -> BaseException:
    try:
        raise RuntimeError("sdk error") from cause
    except RuntimeError as exc:
        return exc


@pytest.mark.parametrize("cause", [
    httpx.ConnectError("x"), httpx.ConnectTimeout("x"), httpx.PoolTimeout("x"),
    ConnectionRefusedError(), UnsupportedModeError("gate"),
])
def test_never_sent(cause):
    assert is_request_never_sent(cause) and is_request_never_sent(_wrapped(cause))
    assert unreported_attempts(None, cost_known=False, error=_wrapped(cause)) == 0


@pytest.mark.parametrize("cause", [
    httpx.ReadTimeout("x"), httpx.WriteTimeout("x"), httpx.ReadError("x"), httpx.RemoteProtocolError("x"),
    TimeoutError(), ConnectionResetError(), ValueError(),
])
def test_maybe_sent_is_unknown(cause):
    assert not is_request_never_sent(_wrapped(cause))
    assert unreported_attempts(None, cost_known=False, error=_wrapped(cause)) == 1


def test_a_cause_cycle_ends():
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    assert is_request_never_sent(a) is False


def test_reserve_without_a_url_says_how_to_go_on():
    with pytest.raises(BudgetUnavailable, match="max_budget_usd"):
        reserve_budget(org_id="o", workspace_id="w", run_id="r")
