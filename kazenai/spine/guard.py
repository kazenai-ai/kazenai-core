"""Single canonical FinOps guard for every LLM / embedding call."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Mapping, Optional, TypeVar, Union

from ..context import get_current_context
from ..cost_engine import TokenCostEngine
from ..deployment import enforcement_fail_closed, finops_reservation_fail_closed
from ..enforcement import BudgetExceeded, BudgetUnavailable, InvalidAttribution
from ..lifecycle_transitions import (
    build_settle_payload,
    create_attempt_identities,
)
from ..schema import KazenEvent, new_id, now_ms, validate_payload
from ..sinks import EventSink, HttpSink, HttpSinkConfig, MemorySink, MultiSink
from . import org_policy as _org_policy
from . import transport as _transport

_log = logging.getLogger("kazenai.spine")
_T = TypeVar("_T")


class _LazyCostEngine:
    """The shared engine, built on first use.

    Importing the SDK must never fail (0.11). Constructing the engine validates
    Control pricing configuration (for example ``KAZENAI_TIER_MISMATCH_MULTIPLIER``),
    so that error now surfaces on the first priced Control call, not at
    ``import kazenai`` in a customer process or a FinOps/Lens service.
    """

    def __init__(self) -> None:
        self._engine: TokenCostEngine | None = None

    def __getattr__(self, name: str) -> Any:
        engine = self.__dict__.get("_engine")
        if engine is None:
            engine = TokenCostEngine()
            self.__dict__["_engine"] = engine
        return getattr(engine, name)


_COST_ENGINE: Any = _LazyCostEngine()

_default_sink_lock = threading.Lock()
_default_sink_instance: EventSink | None = None
_default_sink_key: tuple[str, str, str, str, str] | None = None


def reset_default_sink() -> None:
    """Test/helper: close and drop the process-cached default sink."""
    global _default_sink_instance, _default_sink_key
    with _default_sink_lock:
        sink = _default_sink_instance
        _default_sink_instance = None
        _default_sink_key = None
    if sink is not None:
        try:
            sink.close(deadline_s=1.0)
        except Exception:
            pass


_NO_FINOPS_URL = (
    "FinOps URL not configured, so the call was not sent. Set KAZENAI_FINOPS_URL to use "
    "Agent FinOps. To run on a local limit alone, pass max_budget_usd or budget to monitor() "
    "and leave the KAZENAI_FINOPS_* settings unset."
)


def _finops_url() -> str:
    return (
        os.getenv("KAZENAI_FINOPS_URL", "").strip()
        or os.getenv("KAZENAI_FINOPS_INGEST_URL", "").strip()
    ).rstrip("/")


def _api_key() -> str:
    return (os.getenv("KAZENAI_FINOPS_API_KEY") or os.getenv("KAZENAI_API_KEY") or "").strip()


def _finops_headers(org_id: str = "", *, api_key: str | None = None) -> dict[str, str]:
    """Headers for FinOps budget calls.

    The spine guard runs inside services that authenticate to FinOps with a shared
    service credential. FinOps org binding requires a service credential
    to assert the tenant org it operates on via ``X-Kazen-Act-As-Org``; without it,
    cross-org reserve/reconcile calls are rejected with 403 and enforcement fails closed.

    When ``api_key`` is supplied (frozen on a ReservationHandle), use it instead of
    the current process environment (immutable settlement binding).
    """
    key = (api_key if api_key is not None else _api_key()).strip()
    headers = {"Content-Type": "application/json", "X-API-Key": key}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    tenant_org = (org_id or "").strip()
    if tenant_org:
        headers["X-Kazen-Act-As-Org"] = tenant_org
    try:
        from kazenai.otel import inject_w3c_trace_headers

        inject_w3c_trace_headers(headers)
    except Exception:
        pass
    return headers


def _agentlens_mirror_enabled() -> bool:
    return os.getenv("KAZENAI_AGENTLENS_MIRROR", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _default_sink() -> EventSink:
    """Process-cached MultiSink — one HttpSink worker set per ingest config."""
    global _default_sink_instance, _default_sink_key
    ingest = (
        os.getenv("KAZENAI_FINOPS_INGEST_URL")
        or os.getenv("KAZENAI_FINOPS_URL")
        or os.getenv("KAZENAI_INGEST_URL")
        or ""
    ).strip()
    api_key = _api_key()
    lens = (
        os.getenv("KAZENAI_AGENTLENS_INGEST_URL")
        or os.getenv("KAZENAI_AGENTLENS_URL")
        or os.getenv("KAZENAI_LENS_INGEST_URL")
        or ""
    ).strip()
    lens_key = (
        os.getenv("KAZENAI_AGENTLENS_API_KEY")
        or os.getenv("KAZENAI_LENS_API_KEY")
        or ""
    ).strip()
    mirror = "1" if _agentlens_mirror_enabled() else "0"
    key = (ingest, api_key, lens, lens_key, mirror)
    with _default_sink_lock:
        if _default_sink_instance is not None and _default_sink_key == key:
            return _default_sink_instance
        # Config changed — close previous.
        prev = _default_sink_instance
        _default_sink_instance = None
        _default_sink_key = None
    if prev is not None:
        try:
            prev.close(deadline_s=1.0)
        except Exception:
            pass

    sinks: list[EventSink] = [MemorySink(max_events=2000)]
    org_id = (os.getenv("KAZENAI_ORG_ID") or "").strip()
    from ..ingest_url import normalize_ingest_base_url

    if ingest:
        base = normalize_ingest_base_url(ingest)
        sinks.append(
            HttpSink(
                HttpSinkConfig(
                    ingest_url=base,
                    api_key=api_key,
                    org_id=org_id,
                    extra_headers={"X-Kazen-Source": "sdk-finops"},
                )
            )
        )
    if _agentlens_mirror_enabled() and lens and lens_key:
        base = normalize_ingest_base_url(lens)
        sinks.append(
            HttpSink(
                HttpSinkConfig(
                    ingest_url=base,
                    api_key=lens_key,
                    org_id=org_id,
                    # Metadata mirror only — FinOps must not settle if these are mis-routed.
                    extra_headers={"X-Kazen-Source": "sdk-lens-mirror"},
                )
            )
        )
    sink: EventSink = MultiSink(sinks)
    with _default_sink_lock:
        _default_sink_instance = sink
        _default_sink_key = key
        return sink


def _emit_event(
    event: KazenEvent,
    *,
    event_sink: EventSink | None,
) -> None:
    try:
        validate_payload(event.event_type, event.payload)
    except Exception:
        _log.debug("spine event payload validation skipped", exc_info=True)
    sink = event_sink or _default_sink()
    try:
        sink.emit(event)
    except Exception:
        _log.debug("spine event emit failed", exc_info=True)


def _budget_event(
    *,
    event_type: str,
    org_id: str,
    workspace_id: str,
    run_id: str,
    agent_id: str,
    agent_role: str,
    surface: str,
    project_id: str,
    step_id: str | None,
    parent_step_id: str | None,
    model: str,
    feature: str,
    allowed: bool,
    reason: str = "",
    reserved_cost_usd: float | None = None,
    projected_cost_usd: float | None = None,
    cost_usd: float | None = None,
) -> KazenEvent:
    payload: dict[str, Any] = {
        "allowed": allowed,
        "model": model,
        "feature": feature,
    }
    if reason:
        payload["reason"] = reason
    if reserved_cost_usd is not None:
        payload["reserved_cost_usd"] = reserved_cost_usd
    if projected_cost_usd is not None:
        payload["projected_cost_usd"] = projected_cost_usd
    if cost_usd is not None:
        payload["actual_cost_usd"] = cost_usd
    return KazenEvent(
        schema_version="1.2",
        ts_ms=now_ms(),
        event_id=new_id(),
        org_id=org_id,
        workspace_id=workspace_id,
        project_id=project_id,
        surface=surface,
        agent_id=agent_id,
        agent_role=agent_role,
        run_id=run_id,
        step_id=step_id,
        parent_step_id=parent_step_id,
        event_type=event_type,
        cost_usd=cost_usd,
        payload=payload,
    )


def _extract_usage_cost(model: str, response: Any) -> tuple[int | None, float]:
    """Price from usage. LiteLLM is optional and never authorizes a false zero.

    If LiteLLM is absent, raises, or returns a non-positive cost, fall through to
    the Kazen cost engine. Unknown LiteLLM models must not settle as $0 when the
    engine can still price the model.
    """
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None, 0.0
    try:
        import litellm  # type: ignore

        cost = float(litellm.completion_cost(completion_response=response, model=model) or 0.0)
        if cost > 0:
            total = None
            if isinstance(usage, dict):
                total = usage.get("total_tokens")
            else:
                total = getattr(usage, "total_tokens", None)
            return (int(total) if total is not None else None), cost
        # cost <= 0: treat as "LiteLLM could not price" — never as settled zero.
    except Exception:
        pass
    _in, _out, cost = _COST_ENGINE.from_usage(model=model, usage=usage)
    total_tokens = (_in or 0) + (_out or 0)
    return (total_tokens or None), float(cost or 0.0)


def _embedding_cost(model: str, response: Any, texts: list[str]) -> float:
    """Optional LiteLLM helper; never prefer a false zero over engine pricing."""
    try:
        import litellm  # type: ignore

        cost = float(litellm.embedding_cost(model=model, response=response) or 0.0)
        if cost > 0:
            return cost
    except Exception:
        pass
    usage = getattr(response, "usage", None) or (response.get("usage") if isinstance(response, dict) else None)
    if usage is not None:
        _in, _out, cost = _COST_ENGINE.from_usage(model=model, usage=usage)
        if cost > 0:
            return float(cost)
    # Conservative fallback: ~4 chars per token
    est_tokens = sum(max(1, len(t) // 4) for t in texts)
    return float(_COST_ENGINE.cost_usd(model=model, input_tokens=est_tokens, output_tokens=0))


def _apply_feature(body: dict[str, Any], feature: str | None) -> None:
    feat = (feature or "").strip()
    if feat:
        body["feature"] = feat


def _apply_attribution(
    body: dict[str, Any],
    *,
    feature: str | None = None,
    business_subject_ref: str | None = None,
    feature_id: str | None = None,
    workflow_id: str | None = None,
    operation_id: str | None = None,
    attempt_id: str | None = None,
) -> None:
    """Attach business attribution metadata to a FinOps reserve/check body."""
    from ..attribution import attribution_for_reserve_body

    attrs = attribution_for_reserve_body(
        business_subject_ref=business_subject_ref,
        feature_id=feature_id,
        workflow_id=workflow_id,
        operation_id=operation_id,
        attempt_id=attempt_id,
        feature=feature,
    )
    # Prefer explicit feature kwarg for legacy ``feature`` when no feature_id resolved.
    if feature and not attrs.get("feature"):
        _apply_feature(body, feature)
    body.update(attrs)


def _lifecycle_budget_enabled() -> bool:
    """Control profile: use /reserve+/settle with call/attempt/reservation IDs.

    ``KAZENAI_FINOPS_STRICT_BUDGET`` alone does not enable the transactional
    lifecycle — see ``kazenai.lifecycle_config``.
    """
    from kazenai.lifecycle_config import lifecycle_budget_enabled

    return lifecycle_budget_enabled()


@dataclass
class ReservationHandle:
    """Pre-call reservation result. Float-compatible for legacy callers.

    When ``lifecycle`` is True, settlement uses the frozen FinOps binding
    captured at admission (URL/credential/org/workspace/failure policy), not the
    live process environment — so mid-flight env mutation cannot redirect cleanup.
    """

    reserved_cost_usd: float
    reservation_id: str = ""
    call_id: str = ""
    attempt: int = 1
    reserved_usd_micros: int = 0
    lifecycle: bool = False
    idempotency_key: str = ""
    decision_id: str = ""
    business_subject_ref: str = ""
    feature_id: str = ""
    workflow_id: str = ""
    # Immutable settlement destination / policy (populated at admit).
    finops_base_url: str = ""
    finops_api_key: str = field(default="", repr=False)  # never in logs/tracebacks
    org_id: str = ""
    workspace_id: str = ""
    failure_policy: str = ""
    accounting_owner: str = ""
    enforcement_owner: str = ""
    lifecycle_version: str = ""
    config_version: str = ""
    # Bearer authority for this one reservation. Never logged or repr'd.
    settlement_capability: Optional[str] = field(default=None, repr=False)
    # Agent FinOps was unreachable and the organization chose fail-open: the call
    # runs with local caps only, and there is no reservation to settle.
    fail_open: bool = False
    # FinOps stored the reservation in_flight at admission (start_on_admit), so no
    # separate provider_started is sent.
    started_on_admit: bool = False

    def __float__(self) -> float:
        return float(self.reserved_cost_usd)

    def __bool__(self) -> bool:
        return bool(self.reservation_id) or float(self.reserved_cost_usd) > 0.0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, float)):
            return float(self.reserved_cost_usd) == float(other)
        if isinstance(other, ReservationHandle):
            return (
                self.reservation_id == other.reservation_id
                and float(self.reserved_cost_usd) == float(other.reserved_cost_usd)
            )
        return NotImplemented

    def settlement_base_url(self) -> str:
        return (self.finops_base_url or _finops_url()).rstrip("/")

    def settlement_api_key(self) -> str:
        return (self.finops_api_key or _api_key()).strip()

    def settlement_org_id(self, fallback: str = "") -> str:
        return (self.org_id or fallback or "").strip()


def _usd_to_micros_ceil(usd: float) -> int:
    """Round a USD amount up to whole micro-dollars.

    Costs are float sums (tokens x rate), so 0.000102 can arrive as
    0.00010200000000000001; ceiling that directly charges 103 micros for a
    102-micro call. Snap to nano-dollars first: float noise is far below 1e-9,
    while a genuine sub-micro fraction (3.3 micros) still rounds up.
    """
    from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN

    nanos = Decimal(str(usd)).quantize(Decimal("1e-9"), rounding=ROUND_HALF_EVEN)
    micros = int((nanos * Decimal(1_000_000)).to_integral_value(rounding=ROUND_CEILING))
    return max(0, micros)


def _micros_to_usd(micros: int) -> float:
    return float(micros) / 1_000_000.0


def _owner_noop_handle(*, call_id: str | None, attempt: int) -> ReservationHandle:
    """Noop handle when an outer owner (gateway) already authorized this attempt.

    It has no settlement capability, so the SDK never advances or settles the
    owner's reservation (no second debit).
    """
    from ..enforcement_owner import gateway_owns_enforcement, get_enforcement_owner

    owner = get_enforcement_owner()
    return ReservationHandle(
        reserved_cost_usd=0.0,
        reservation_id=(owner.reservation_id if owner else "") or "",
        call_id=(owner.call_id if owner else None) or (call_id or ""),
        attempt=int((owner.attempt if owner and owner.attempt is not None else None) or attempt or 1),
        lifecycle=_lifecycle_budget_enabled() or gateway_owns_enforcement(),
        decision_id=(owner.decision_id if owner else "") or "",
    )


def reserve_budget(
    *,
    org_id: str,
    workspace_id: str,
    run_id: str,
    model: str = "",
    input_tokens: int = 1000,
    estimated_cost_usd: float | None = None,
    increment_step: bool = True,
    feature: str | None = None,
    call_id: str | None = None,
    attempt: int = 1,
    idempotency_key: str | None = None,
    business_subject_ref: str | None = None,
    feature_id: str | None = None,
    workflow_id: str | None = None,
    operation_id: str | None = None,
    attempt_id: str | None = None,
) -> Union[ReservationHandle, float]:
    """Atomic pre-call FinOps reserve. Raises BudgetExceeded (402) or BudgetUnavailable.

    Under Control/strict lifecycle mode, calls ``POST /v1/budget/reserve`` and returns
    a ``ReservationHandle`` carrying reservation_id/call_id/attempt. Legacy mode keeps
    ``POST /v1/budget/check`` and returns a float (tests may also receive a Handle that
    compares equal to floats).

    Attribution fields prefer ambient ``AttributionContext`` then these kwargs.
    """
    from ..enforcement_owner import assert_sdk_may_reserve, bind_decision_refs, should_skip_sdk_reserve

    if should_skip_sdk_reserve():
        return _owner_noop_handle(call_id=call_id, attempt=attempt)

    assert_sdk_may_reserve()

    base = _finops_url()
    if not base:
        if enforcement_fail_closed():
            raise BudgetUnavailable(_NO_FINOPS_URL)
        return ReservationHandle(reserved_cost_usd=0.0) if _lifecycle_budget_enabled() else 0.0

    if _lifecycle_budget_enabled():
        handle = _reserve_lifecycle(
            base=base,
            org_id=org_id,
            workspace_id=workspace_id,
            run_id=run_id,
            model=model,
            input_tokens=input_tokens,
            estimated_cost_usd=estimated_cost_usd,
            feature=feature,
            call_id=call_id,
            attempt=attempt,
            idempotency_key=idempotency_key,
            business_subject_ref=business_subject_ref,
            feature_id=feature_id,
            workflow_id=workflow_id,
            operation_id=operation_id,
            attempt_id=attempt_id,
        )
        if getattr(handle, "reservation_id", None) or getattr(handle, "decision_id", None):
            bind_decision_refs(
                decision_id=str(getattr(handle, "decision_id", "") or "") or None,
                reservation_id=str(handle.reservation_id or "") or None,
                call_id=str(getattr(handle, "call_id", "") or call_id or ""),
                attempt=int(getattr(handle, "attempt", None) or attempt or 1),
            )
        return handle

    body: dict[str, Any] = {
        "org_id": org_id,
        "workspace_id": workspace_id,
        "run_id": run_id,
        "reserve": True,
        "increment_step": increment_step,
        "model": model or None,
        "input_tokens": int(input_tokens),
    }
    if estimated_cost_usd is not None:
        body["estimated_cost_usd"] = float(estimated_cost_usd)
        body["projected_spend_usd"] = float(estimated_cost_usd)
    _apply_attribution(
        body,
        feature=feature,
        business_subject_ref=business_subject_ref,
        feature_id=feature_id,
        workflow_id=workflow_id,
        operation_id=operation_id,
        attempt_id=attempt_id,
    )

    data = json.dumps({k: v for k, v in body.items() if v is not None}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/budget/check",
        data=data,
        headers=_finops_headers(org_id),
        method="POST",
    )
    try:
        with _transport.urlopen(req, timeout=_reserve_timeout_s()) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            reserved = float(payload.get("estimated_cost_usd") or 0.0)
            decision_id = str(payload.get("decision_id") or "") or None
            reservation_id = str(payload.get("reservation_id") or "") or None
            if decision_id or reservation_id:
                bind_decision_refs(
                    decision_id=decision_id,
                    reservation_id=reservation_id,
                    call_id=call_id,
                    attempt=attempt,
                )
            return reserved
    except urllib.error.HTTPError as exc:
        if exc.code == 402:
            try:
                reason = _denial_reason(json.loads(exc.read().decode("utf-8")), "reason", "detail")
            except Exception:
                reason = "budget exhausted"
            raise BudgetExceeded(f"Pre-call reservation denied: {reason}") from exc
        if finops_reservation_fail_closed():
            raise BudgetUnavailable(f"Pre-call reservation HTTP {exc.code}") from exc
        return 0.0
    except (BudgetExceeded, BudgetUnavailable):
        raise
    except Exception as exc:
        if finops_reservation_fail_closed() or enforcement_fail_closed():
            raise BudgetUnavailable(f"Pre-call reservation unavailable: {exc}") from exc
        return 0.0


def _reserve_timeout_s() -> float:
    """Timeout of one reservation attempt. It includes setting up the connection, which
    the first call in a new process does (TCP and TLS, two round trips more), so the
    default leaves room for a host far away. 0.8 s until 1.2.1."""
    return float(os.getenv("KAZENAI_FINOPS_RESERVE_TIMEOUT_S", "2.0") or "2.0")


# A reservation that got no answer (a timeout, a refused or dropped connection, or a
# 502/503/504 from a proxy) is sent once more, with the same body and so the same
# idempotency key. If the first attempt was admitted after all, Agent FinOps answers
# the second with that same reservation: a retry never reserves twice.
_RESERVE_RETRY_STATUSES = frozenset({502, 503, 504})


def _reserve_retry_delay_s() -> float:
    import random

    return 0.05 + random.random() * 0.1


def _reserve_retryable(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RESERVE_RETRY_STATUSES
    return _is_unavailable(exc)


def _reserve_urlopen(req: urllib.request.Request) -> Any:
    """``_transport.urlopen`` for a lifecycle reservation, with the one retry above."""
    try:
        return _transport.urlopen(req, timeout=_reserve_timeout_s())
    except Exception as exc:
        if not _reserve_retryable(exc):
            raise
        _log.info("Agent FinOps reservation got no answer (%s); retrying once", type(exc).__name__)
    time.sleep(_reserve_retry_delay_s())
    return _transport.urlopen(req, timeout=_reserve_timeout_s())


async def _reserve_post_async(client: Any, url: str, **kwargs: Any) -> Any:
    """Async ``client.post`` for a lifecycle reservation, with the one retry above."""
    try:
        resp = await client.post(url, **kwargs)
        if resp.status_code not in _RESERVE_RETRY_STATUSES:
            return resp
        reason = f"HTTP {resp.status_code}"
    except Exception as exc:
        if not _is_unavailable(exc):
            raise
        reason = type(exc).__name__
    _log.info("Agent FinOps reservation got no answer (%s); retrying once", reason)
    await asyncio.sleep(_reserve_retry_delay_s())
    return await client.post(url, **kwargs)


def _handle_settlement_evidence(handle: Any) -> dict[str, Any]:
    """Token components and modifiers for FinOps to re-price; never raises."""
    pricing = getattr(handle, "pricing_call", None)
    if pricing is None:
        return {}
    try:
        from ..request_pricing import settlement_evidence

        return settlement_evidence(pricing)
    except Exception:
        _log.debug("settlement evidence unavailable", exc_info=True)
        return {}


def _is_tier_breaker(status: int | None, detail: Any) -> bool:
    """FinOps 409 ``tier_breaker``: admission is closed until an operator resolves it (1.4)."""
    return status == 409 and isinstance(detail, dict) and str(detail.get("error_code") or "") == "tier_breaker"


def _is_invalid_attribution(detail: Any) -> bool:
    """FinOps refused the call's customer or feature ID (``invalid_attribution``).

    That is the caller's error and an answer, not an outage: it is checked before the
    402 and fail-open branches, whatever the HTTP status.
    """
    if not isinstance(detail, dict):
        return False
    if isinstance(detail.get("detail"), dict):
        detail = detail["detail"]
    return str(detail.get("error_code") or "") == "invalid_attribution"


def _capacity_hint(detail: dict) -> str:
    """For an over-limit refusal: what this call could cost (its hold) against what's left.

    The hold is the call's worst case, so with no ``max_tokens`` it can be far above
    what the call would really cost; a lower ``max_tokens`` lowers it.
    """
    receipt = detail.get("decision_receipt")
    if not isinstance(receipt, dict) or receipt.get("reason_code") != "insufficient_capacity":
        return ""
    hold = receipt.get("requested_estimate_usd_micros")
    left = receipt.get("remaining_capacity_usd_micros")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (hold, left)):
        return ""
    return (
        f" (this call can cost up to ${hold / 1_000_000:.6f} and ${max(left, 0) / 1_000_000:.6f} is left;"
        " a lower max_tokens lowers what a call can cost)"
    )


def _denial_reason(detail: Any, *fields: str) -> str:
    """Why FinOps refused a reservation, for the ``BudgetExceeded`` message.

    The first non-empty of ``fields``, else the receipt's determining constraint
    (a paused org returns the closed reserve shape with no reason field), else
    "budget exhausted". An over-limit refusal adds the call's hold and what's left.
    """
    if not isinstance(detail, dict):
        return "budget exhausted"
    if isinstance(detail.get("detail"), dict):
        detail = detail["detail"]
    hint = _capacity_hint(detail)
    for name in fields:
        if detail.get(name):
            return str(detail[name]) + hint
    receipt = detail.get("decision_receipt")
    constraint = receipt.get("determining_constraint") if isinstance(receipt, dict) else None
    if isinstance(constraint, dict) and constraint.get("detail"):
        return str(constraint["detail"]) + hint
    return "budget exhausted"


def _raise_if_invalid_attribution(detail: Any, cause: BaseException | None = None) -> None:
    if _is_invalid_attribution(detail):
        reason = _denial_reason(detail, "reason")
        raise InvalidAttribution(
            f"Pre-call reservation refused the call's customer or feature ID: {reason}"
        ) from cause


def _parse_finops_http_error(exc: Exception) -> tuple[int | None, Any]:
    """Normalize urllib / httpx HTTP errors to (status_code, detail)."""
    status: int | None = None
    raw = ""
    if isinstance(exc, urllib.error.HTTPError):
        status = int(exc.code)
        try:
            raw = exc.read().decode("utf-8") if hasattr(exc, "read") else ""
        except Exception:
            raw = ""
    else:
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                status = int(getattr(response, "status_code", None) or 0) or None
            except Exception:
                status = None
            try:
                raw = response.text or ""
            except Exception:
                raw = ""
    detail: Any = {}
    try:
        detail = json.loads(raw) if raw else {}
        if isinstance(detail.get("detail"), dict):
            detail = detail["detail"]
    except Exception:
        detail = {"reason": raw}
    return status, detail


def _capture_settlement_binding(
    *,
    base: str,
    org_id: str,
    workspace_id: str,
) -> dict[str, str]:
    """Freeze admit-time FinOps destination + effective lifecycle policy."""
    from kazenai.lifecycle_config import (
        map_accounting_owner_to_enforcement,
        resolve_effective_lifecycle,
    )

    cfg = resolve_effective_lifecycle()
    return {
        "finops_base_url": (base or "").rstrip("/"),
        "finops_api_key": _api_key(),
        "org_id": (org_id or "").strip(),
        "workspace_id": (workspace_id or "").strip() or "default",
        "failure_policy": str(cfg.failure_policy or ""),
        "accounting_owner": str(cfg.accounting_owner or ""),
        "enforcement_owner": map_accounting_owner_to_enforcement(cfg.accounting_owner),
        "lifecycle_version": str(cfg.lifecycle_version or ""),
        "config_version": str(cfg.config_version or ""),
    }


# Cache key: (base_url, org_id, api_key_fingerprint) — identity-scoped.
_LIFECYCLE_CAP_CACHE: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}
# Single flight for the capability fetch (sync: a lock per cache key; async: one
# future per event loop and cache key).
_LIFECYCLE_FETCH_LOCKS: dict[tuple[str, str, str], threading.Lock] = {}
_LIFECYCLE_FETCH_LOCKS_GUARD = threading.Lock()
_LIFECYCLE_IN_FLIGHT: dict[tuple[int, tuple[str, str, str]], "asyncio.Future[dict[str, Any] | None]"] = {}


def _effective_api_key(api_key: str | None) -> str:
    return (api_key if api_key is not None else _api_key()).strip()


def _lifecycle_cap_cache_key(
    base: str,
    *,
    org_id: str = "",
    api_key: str | None = None,
) -> tuple[str, str, str]:
    import hashlib

    url = (base or "").rstrip("/")
    org = (org_id or "").strip()
    key = (api_key if api_key is not None else _api_key()).strip()
    fp = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else ""
    return (url, org, fp)


def _lifecycle_fetch_lock(cache_key: tuple[str, str, str]) -> threading.Lock:
    with _LIFECYCLE_FETCH_LOCKS_GUARD:
        lock = _LIFECYCLE_FETCH_LOCKS.get(cache_key)
        if lock is None:
            lock = _LIFECYCLE_FETCH_LOCKS[cache_key] = threading.Lock()
        return lock


def _fetch_server_lifecycle_capabilities(
    base: str,
    *,
    org_id: str = "",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Authenticated GET /v1/budget/lifecycle with a short process cache.

    One fetch per FinOps, org and key at a time: concurrent first calls wait for
    the same answer instead of each sending the request."""
    cache_key = _lifecycle_cap_cache_key(base, org_id=org_id, api_key=api_key)
    if not cache_key[0]:
        return {}
    cached = _LIFECYCLE_CAP_CACHE.get(cache_key)
    if cached and (time.time() - cached[0]) < 30.0:
        return cached[1]
    with _lifecycle_fetch_lock(cache_key):
        return _fetch_server_lifecycle_capabilities_once(base, org_id=org_id, api_key=api_key)


def _fetch_server_lifecycle_capabilities_once(
    base: str,
    *,
    org_id: str = "",
    api_key: str | None = None,
) -> dict[str, Any]:
    import time

    cache_key = _lifecycle_cap_cache_key(base, org_id=org_id, api_key=api_key)
    url = cache_key[0]
    if not url:
        return {}
    now = time.time()
    cached = _LIFECYCLE_CAP_CACHE.get(cache_key)
    if cached and (now - cached[0]) < 30.0:
        return cached[1]
    headers = _finops_headers(org_id, api_key=api_key)
    req = urllib.request.Request(
        f"{url}/v1/budget/lifecycle",
        headers=headers,
        method="GET",
    )
    try:
        with _transport.urlopen(req, timeout=_reserve_timeout_s()) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                payload = {}
            _LIFECYCLE_CAP_CACHE[cache_key] = (now, payload)
            _org_policy.remember(url, org_id, payload, api_key=_effective_api_key(api_key))
            return payload
    except Exception:
        _log.debug("server lifecycle capability fetch failed", exc_info=True)
        return {}


async def _fetch_server_lifecycle_capabilities_async(
    base: str,
    *,
    org_id: str = "",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Native async GET /v1/budget/lifecycle (does not block the event loop).

    One fetch per event loop, FinOps, org and key at a time: concurrent first calls
    await the same answer. A waiter whose leader was cancelled fetches for itself."""
    cache_key = _lifecycle_cap_cache_key(base, org_id=org_id, api_key=api_key)
    if not cache_key[0]:
        return {}
    cached = _LIFECYCLE_CAP_CACHE.get(cache_key)
    if cached and (time.time() - cached[0]) < 30.0:
        return cached[1]
    loop = asyncio.get_running_loop()
    flight_key = (id(loop), cache_key)
    leader = _LIFECYCLE_IN_FLIGHT.get(flight_key)
    if leader is not None and leader.get_loop() is loop:
        answer = await asyncio.shield(leader)
        if answer is not None:
            return answer
        return await _fetch_server_lifecycle_capabilities_async_once(base, org_id=org_id, api_key=api_key)
    future: asyncio.Future[dict[str, Any] | None] = loop.create_future()
    _LIFECYCLE_IN_FLIGHT[flight_key] = future
    answer: dict[str, Any] | None = None
    try:
        answer = await _fetch_server_lifecycle_capabilities_async_once(base, org_id=org_id, api_key=api_key)
        return answer
    finally:
        if _LIFECYCLE_IN_FLIGHT.get(flight_key) is future:
            del _LIFECYCLE_IN_FLIGHT[flight_key]
        if not future.done():
            future.set_result(answer)


async def _fetch_server_lifecycle_capabilities_async_once(
    base: str,
    *,
    org_id: str = "",
    api_key: str | None = None,
) -> dict[str, Any]:
    import time

    import httpx

    cache_key = _lifecycle_cap_cache_key(base, org_id=org_id, api_key=api_key)
    url = cache_key[0]
    if not url:
        return {}
    now = time.time()
    cached = _LIFECYCLE_CAP_CACHE.get(cache_key)
    if cached and (now - cached[0]) < 30.0:
        return cached[1]
    headers = _finops_headers(org_id, api_key=api_key)
    try:
        timeout = httpx.Timeout(_reserve_timeout_s())
        async with _transport.async_session(timeout) as client:
            resp = await client.get(f"{url}/v1/budget/lifecycle", headers=headers)
            if resp.status_code != 200:
                return {}
            payload = resp.json()
            if not isinstance(payload, dict):
                payload = {}
            _LIFECYCLE_CAP_CACHE[cache_key] = (now, payload)
            _org_policy.remember(url, org_id, payload, api_key=_effective_api_key(api_key))
            return payload
    except Exception:
        _log.debug("async server lifecycle capability fetch failed", exc_info=True)
        return {}


def _looks_like_lifecycle_capabilities(payload: Mapping[str, Any]) -> bool:
    """True when payload is a lifecycle diagnostics / capabilities document."""
    if not payload:
        return False
    caps = payload.get("capabilities")
    if isinstance(caps, Mapping) and "reservation_settlement" in caps:
        return True
    if "reservation_settlement" in payload and "reservation_id" not in payload:
        return True
    return isinstance(payload.get("effective_lifecycle"), Mapping)


def _apply_lifecycle_capability_gate(
    caps: Mapping[str, Any], *, base: str = "", org_id: str = "", api_key: str | None = None
) -> None:
    """Shared Control gate after capabilities are fetched (sync or async)."""
    from kazenai.lifecycle_config import (
        ClientServerLifecycleMismatch,
        assert_compatible_with_server,
    )

    # Hermetic mocks often return reserve bodies for every urlopen; those must
    # not be interpreted as a negative capability advertisement.
    if not _looks_like_lifecycle_capabilities(caps):
        if enforcement_fail_closed() or finops_reservation_fail_closed():
            if _org_policy.allows_fail_open(base, org_id, api_key=_effective_api_key(api_key)):
                return  # the reserve decides; it fails open only if FinOps stays unreachable
            raise BudgetUnavailable(
                "FinOps lifecycle capabilities unavailable before Control reserve"
            )
        return
    try:
        assert_compatible_with_server(caps)
    except ClientServerLifecycleMismatch as exc:
        raise BudgetUnavailable(str(exc)) from exc


def _ensure_server_lifecycle_compatible(
    base: str,
    *,
    org_id: str = "",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Pre-dispatch Control gate: client/server lifecycle must agree. Returns the
    capabilities document ({} outside reservation settlement)."""
    from kazenai.lifecycle_config import resolve_effective_lifecycle

    if not resolve_effective_lifecycle().uses_reservation_settlement:
        return {}
    caps = _fetch_server_lifecycle_capabilities(base, org_id=org_id, api_key=api_key)
    _apply_lifecycle_capability_gate(caps, base=base, org_id=org_id, api_key=api_key)
    return caps


async def _ensure_server_lifecycle_compatible_async(
    base: str,
    *,
    org_id: str = "",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Async twin of ``_ensure_server_lifecycle_compatible``."""
    from kazenai.lifecycle_config import resolve_effective_lifecycle

    if not resolve_effective_lifecycle().uses_reservation_settlement:
        return {}
    caps = await _fetch_server_lifecycle_capabilities_async(
        base, org_id=org_id, api_key=api_key
    )
    _apply_lifecycle_capability_gate(caps, base=base, org_id=org_id, api_key=api_key)
    return caps


def _offers_start_on_admit(caps: Mapping[str, Any]) -> bool:
    """FinOps records "dispatch may occur" at admission, so no separate start is sent."""
    advertised = caps.get("capabilities") if isinstance(caps, Mapping) else None
    return isinstance(advertised, Mapping) and advertised.get("start_on_admit") is True


def _handle_to_reservation(
    payload: dict[str, Any],
    *,
    cid: str,
    att: int,
    micros: int,
    idem: str,
    business_subject_ref: str | None,
    feature_id: str | None,
    workflow_id: str | None,
    binding: Mapping[str, str] | None = None,
) -> ReservationHandle:
    reserved_micros = int(payload.get("reserved_usd_micros") or micros)
    decision_id = str(payload.get("decision_id") or "")
    receipt = payload.get("decision_receipt") if isinstance(payload.get("decision_receipt"), dict) else {}
    if not decision_id and receipt:
        decision_id = str(receipt.get("decision_id") or "")
    economics = (
        receipt.get("economics")
        if isinstance(receipt.get("economics"), dict)
        else {}
    )
    if not economics and isinstance(receipt.get("attribution"), dict):
        legacy = receipt["attribution"]
        economics = (
            legacy.get("economics")
            if isinstance(legacy.get("economics"), dict)
            else {}
        )
    bind = dict(binding or {})
    capability = str(payload.get("settlement_capability") or "").strip()
    # A successful lifecycle admission without a capability must not fall
    # through to owner-only settlement.
    if payload.get("allowed", True) is not False and str(payload.get("reservation_id") or "") and not capability:
        raise BudgetUnavailable("lifecycle reserve response omitted settlement_capability")
    return ReservationHandle(
        reserved_cost_usd=_micros_to_usd(reserved_micros),
        reservation_id=str(payload.get("reservation_id") or ""),
        call_id=str(payload.get("call_id") or cid),
        attempt=int(payload.get("attempt") or att),
        reserved_usd_micros=reserved_micros,
        lifecycle=True,
        idempotency_key=idem,
        decision_id=decision_id,
        business_subject_ref=str(
            payload.get("business_subject_ref")
            or economics.get("business_subject_ref")
            or business_subject_ref
            or ""
        ),
        feature_id=str(
            payload.get("feature_id")
            or economics.get("feature_id")
            or feature_id
            or ""
        ),
        workflow_id=str(
            payload.get("workflow_id")
            or economics.get("workflow_id")
            or workflow_id
            or ""
        ),
        finops_base_url=str(bind.get("finops_base_url") or ""),
        finops_api_key=str(bind.get("finops_api_key") or ""),
        org_id=str(bind.get("org_id") or ""),
        workspace_id=str(bind.get("workspace_id") or ""),
        failure_policy=str(bind.get("failure_policy") or ""),
        accounting_owner=str(bind.get("accounting_owner") or ""),
        enforcement_owner=str(bind.get("enforcement_owner") or ""),
        lifecycle_version=str(bind.get("lifecycle_version") or ""),
        config_version=str(bind.get("config_version") or ""),
        settlement_capability=capability or None,
        started_on_admit=str(payload.get("state") or "") == "in_flight",
    )


def _catalog_reserve_overlay(micros: int) -> tuple[int, dict[str, Any]]:
    """Attach the active catalog decision. The integer micros from that decision win over the float ceil."""
    from kazenai.pricing_context import current_pricing

    pricing = current_pricing()
    decision = getattr(pricing, "decision", None)
    if decision is None or not hasattr(decision, "reserve_body_fields"):
        return micros, {}
    fields = dict(decision.reserve_body_fields())
    exact = getattr(decision, "reserved_micro_usd", None)
    if isinstance(exact, int) and not isinstance(exact, bool) and exact >= 0:
        micros = exact
    return micros, fields


_UNAVAILABLE_STATUSES = frozenset({408, 429})


def _unavailable_status(status: Optional[int]) -> bool:
    """FinOps answered with "not now", never with a decision about this call."""
    code = int(status or 0)
    return code in _UNAVAILABLE_STATUSES or code >= 500


def _is_unavailable(exc: BaseException) -> bool:
    """No answer from FinOps: no connection, a timeout, a dropped connection, or 408/429/5xx."""
    if isinstance(exc, urllib.error.HTTPError):
        return _unavailable_status(exc.code)
    if isinstance(exc, OSError):  # URLError, TimeoutError, ConnectionError, socket errors
        return True
    import http.client

    if isinstance(exc, http.client.HTTPException):
        return True
    try:
        import httpx

        return isinstance(exc, httpx.TransportError)
    except Exception:
        return False


def _allows_fail_open(base: str, org_id: str, binding: Mapping[str, str]) -> bool:
    return _org_policy.allows_fail_open(base, org_id, api_key=str(binding.get("finops_api_key") or ""))


def _fail_open_handle(
    *, cid: str, att: int, base: str, org_id: str, binding: Mapping[str, str], reason: str
) -> ReservationHandle:
    """The organization chose fail-open: run with local caps only, nothing to settle."""
    reported = _org_policy.reported_org_id(base, org_id, api_key=str(binding.get("finops_api_key") or ""))
    _org_policy.note_fail_open_call(reported, reason)
    return ReservationHandle(
        reserved_cost_usd=0.0,
        call_id=cid,
        attempt=att,
        lifecycle=True,
        fail_open=True,
        finops_base_url=base,
        org_id=org_id,
    )


def _reserve_lifecycle(
    *,
    base: str,
    org_id: str,
    workspace_id: str,
    run_id: str,
    model: str,
    input_tokens: int,
    estimated_cost_usd: float | None,
    feature: str | None,
    call_id: str | None,
    attempt: int,
    idempotency_key: str | None,
    business_subject_ref: str | None = None,
    feature_id: str | None = None,
    workflow_id: str | None = None,
    operation_id: str | None = None,
    attempt_id: str | None = None,
) -> ReservationHandle:
    identities = create_attempt_identities(
        operation_id=operation_id,
        call_id=call_id,
        attempt=attempt,
        attempt_id=attempt_id,
        idempotency_key=idempotency_key,
    )
    cid = identities.call_id
    att = identities.attempt
    idem = identities.idempotency_key
    if estimated_cost_usd is not None:
        est_usd = float(estimated_cost_usd)
    else:
        try:
            est_usd = float(
                _COST_ENGINE.cost_usd(
                    model=model or "unknown",
                    input_tokens=int(input_tokens),
                    output_tokens=0,
                )
                or 0.01
            )
        except Exception:
            est_usd = 0.01
    if est_usd <= 0:
        est_usd = 0.01
    micros, pricing_fields = _catalog_reserve_overlay(_usd_to_micros_ceil(est_usd))
    binding = _capture_settlement_binding(base=base, org_id=org_id, workspace_id=workspace_id)
    caps = _ensure_server_lifecycle_compatible(
        base,
        org_id=org_id,
        api_key=binding.get("finops_api_key"),
    )
    body: dict[str, Any] = {
        "lifecycle_version": "reservation.lifecycle.v1",
        "call_id": cid,
        "attempt": att,
        "idempotency_key": idem,
        "org_id": org_id,
        "workspace_id": workspace_id,
        "estimated_usd_micros": micros,
        "run_id": run_id or "",
    }
    body.update(pricing_fields)
    _apply_attribution(
        body,
        feature=feature,
        business_subject_ref=business_subject_ref,
        feature_id=feature_id,
        workflow_id=workflow_id,
        operation_id=operation_id,
        attempt_id=attempt_id or identities.attempt_id,
    )
    start = _offers_start_on_admit(caps)
    if start:
        body["start_on_admit"] = True
    data = json.dumps(body).encode("utf-8")
    from kazenai.otel import build_control_attributes, control_span, record_span_event

    with control_span(
        "kazenai.admission",
        kind="client",
        attributes=build_control_attributes(
            call_id=cid,
            attempt=att,
            attempt_id=identities.attempt_id,
            operation_id=operation_id,
            workflow_id=workflow_id,
            feature_id=feature_id or feature,
            business_subject_ref=business_subject_ref,
            model=model,
            reserved_usd_micros=micros,
            economic_state="reserving",
        ),
    ) as span:
        # Inject W3C headers inside the admission span.
        req = urllib.request.Request(
            f"{base}/v1/budget/reserve",
            data=data,
            headers=_finops_headers(org_id, api_key=binding.get("finops_api_key")),
            method="POST",
        )
        try:
            with _reserve_urlopen(req) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                handle = _handle_to_reservation(
                    payload,
                    cid=cid,
                    att=att,
                    micros=micros,
                    idem=idem,
                    business_subject_ref=business_subject_ref,
                    feature_id=feature_id or feature,
                    workflow_id=workflow_id,
                    binding=binding,
                )
                record_span_event(
                    span,
                    "reservation.lifecycle.reserved",
                    {
                        "kazenai.economic.reservation_id": handle.reservation_id or "",
                        "kazenai.decision.id": handle.decision_id or "",
                    },
                )
                return handle
        except urllib.error.HTTPError as exc:
            status, detail = _parse_finops_http_error(exc)
            _raise_if_invalid_attribution(detail, exc)
            if status == 402 or _is_tier_breaker(status, detail):
                reason = _denial_reason(detail, "reason", "error_code")
                raise BudgetExceeded(f"Pre-call reservation denied: {reason}") from exc
            if start and (status is None or status >= 500):
                _abandon_admission(base=base, org_id=org_id, body=body, api_key=binding.get("finops_api_key"))
            if finops_reservation_fail_closed():
                if _unavailable_status(status) and _allows_fail_open(base, org_id, binding):
                    return _fail_open_handle(
                        cid=cid, att=att, base=base, org_id=org_id, binding=binding, reason=f"HTTP {status}"
                    )
                raise BudgetUnavailable(f"Pre-call reservation HTTP {status}") from exc
            return ReservationHandle(reserved_cost_usd=0.0, call_id=cid, attempt=att, lifecycle=True)
        except (BudgetExceeded, BudgetUnavailable):
            raise
        except Exception as exc:
            if start:
                # No answer: FinOps may have admitted it in_flight. Nothing was dispatched.
                _abandon_admission(base=base, org_id=org_id, body=body, api_key=binding.get("finops_api_key"))
            if finops_reservation_fail_closed() or enforcement_fail_closed():
                if _is_unavailable(exc) and _allows_fail_open(base, org_id, binding):
                    return _fail_open_handle(
                        cid=cid, att=att, base=base, org_id=org_id, binding=binding, reason=type(exc).__name__
                    )
                raise BudgetUnavailable(f"Pre-call reservation unavailable: {exc}") from exc
            return ReservationHandle(reserved_cost_usd=0.0, call_id=cid, attempt=att, lifecycle=True)


def _build_lifecycle_reserve_body(
    *,
    org_id: str,
    workspace_id: str,
    run_id: str,
    model: str,
    input_tokens: int,
    estimated_cost_usd: float | None,
    feature: str | None,
    call_id: str | None,
    attempt: int,
    idempotency_key: str | None,
    business_subject_ref: str | None,
    feature_id: str | None,
    workflow_id: str | None,
    operation_id: str | None,
    attempt_id: str | None,
) -> tuple[dict[str, Any], Any, int]:
    """Shared reserve request body + identities + estimated micros."""
    identities = create_attempt_identities(
        operation_id=operation_id,
        call_id=call_id,
        attempt=attempt,
        attempt_id=attempt_id,
        idempotency_key=idempotency_key,
    )
    if estimated_cost_usd is not None:
        est_usd = float(estimated_cost_usd)
    else:
        try:
            est_usd = float(
                _COST_ENGINE.cost_usd(
                    model=model or "unknown",
                    input_tokens=int(input_tokens),
                    output_tokens=0,
                )
                or 0.01
            )
        except Exception:
            est_usd = 0.01
    if est_usd <= 0:
        est_usd = 0.01
    micros, pricing_fields = _catalog_reserve_overlay(_usd_to_micros_ceil(est_usd))
    body: dict[str, Any] = {
        "lifecycle_version": "reservation.lifecycle.v1",
        "call_id": identities.call_id,
        "attempt": identities.attempt,
        "idempotency_key": identities.idempotency_key,
        "org_id": org_id,
        "workspace_id": workspace_id,
        "estimated_usd_micros": micros,
        "run_id": run_id or "",
    }
    body.update(pricing_fields)
    _apply_attribution(
        body,
        feature=feature,
        business_subject_ref=business_subject_ref,
        feature_id=feature_id,
        workflow_id=workflow_id,
        operation_id=operation_id,
        attempt_id=attempt_id or identities.attempt_id,
    )
    return body, identities, micros


async def _reserve_lifecycle_async(
    *,
    base: str,
    org_id: str,
    workspace_id: str,
    run_id: str,
    model: str,
    input_tokens: int,
    estimated_cost_usd: float | None,
    feature: str | None,
    call_id: str | None,
    attempt: int,
    idempotency_key: str | None,
    business_subject_ref: str | None = None,
    feature_id: str | None = None,
    workflow_id: str | None = None,
    operation_id: str | None = None,
    attempt_id: str | None = None,
) -> ReservationHandle:
    """Native async lifecycle admission (httpx — does not block the event loop)."""
    import httpx

    # Identities before awaiting admission — crash-safe recovery uses the same key.
    body, identities, micros = _build_lifecycle_reserve_body(
        org_id=org_id,
        workspace_id=workspace_id,
        run_id=run_id,
        model=model,
        input_tokens=input_tokens,
        estimated_cost_usd=estimated_cost_usd,
        feature=feature,
        call_id=call_id,
        attempt=attempt,
        idempotency_key=idempotency_key,
        business_subject_ref=business_subject_ref,
        feature_id=feature_id,
        workflow_id=workflow_id,
        operation_id=operation_id,
        attempt_id=attempt_id,
    )
    cid = identities.call_id
    att = identities.attempt
    idem = identities.idempotency_key
    binding = _capture_settlement_binding(base=base, org_id=org_id, workspace_id=workspace_id)
    caps = await _ensure_server_lifecycle_compatible_async(
        base,
        org_id=org_id,
        api_key=binding.get("finops_api_key"),
    )
    start = _offers_start_on_admit(caps)
    if start:
        body["start_on_admit"] = True
    timeout = httpx.Timeout(_reserve_timeout_s())
    from kazenai.otel import build_control_attributes, control_span, record_span_event

    with control_span(
        "kazenai.admission",
        kind="client",
        attributes=build_control_attributes(
            call_id=cid,
            attempt=att,
            attempt_id=identities.attempt_id,
            operation_id=operation_id,
            workflow_id=workflow_id,
            feature_id=feature_id or feature,
            business_subject_ref=business_subject_ref,
            model=model,
            reserved_usd_micros=micros,
            economic_state="reserving",
        ),
    ) as span:
        try:
            async with _transport.async_session(timeout) as client:
                resp = await _reserve_post_async(
                    client,
                    f"{base}/v1/budget/reserve",
                    content=json.dumps(body),
                    headers=_finops_headers(org_id, api_key=binding.get("finops_api_key")),
                )
                if resp.status_code >= 400:
                    _raise_if_invalid_attribution(
                        _parse_finops_http_error(
                            httpx.HTTPStatusError("reserve", request=resp.request, response=resp)
                        )[1]
                    )
                if resp.status_code == 402:
                    detail: Any = {}
                    try:
                        detail = resp.json()
                        if isinstance(detail.get("detail"), dict):
                            detail = detail["detail"]
                    except Exception:
                        detail = {"reason": resp.text}
                    reason = _denial_reason(detail, "reason", "error_code")
                    raise BudgetExceeded(f"Pre-call reservation denied: {reason}")
                if resp.status_code >= 400:
                    status, detail = _parse_finops_http_error(
                        httpx.HTTPStatusError("reserve", request=resp.request, response=resp)
                    )
                    if _is_tier_breaker(status, detail):
                        reason = detail.get("reason") or "tier breaker open"
                        raise BudgetExceeded(f"Pre-call reservation denied: {reason}")
                    if start and resp.status_code >= 500:
                        _abandon_admission(base=base, org_id=org_id, body=body, api_key=binding.get("finops_api_key"))
                    if finops_reservation_fail_closed():
                        if _unavailable_status(resp.status_code) and _allows_fail_open(base, org_id, binding):
                            return _fail_open_handle(
                                cid=cid,
                                att=att,
                                base=base,
                                org_id=org_id,
                                binding=binding,
                                reason=f"HTTP {resp.status_code}",
                            )
                        raise BudgetUnavailable(
                            f"Pre-call reservation HTTP {resp.status_code}"
                        )
                    return ReservationHandle(
                        reserved_cost_usd=0.0, call_id=cid, attempt=att, lifecycle=True
                    )
                payload = resp.json()
                handle = _handle_to_reservation(
                    payload if isinstance(payload, dict) else {},
                    cid=cid,
                    att=att,
                    micros=micros,
                    idem=idem,
                    business_subject_ref=business_subject_ref,
                    feature_id=feature_id or feature,
                    workflow_id=workflow_id,
                    binding=binding,
                )
                record_span_event(
                    span,
                    "reservation.lifecycle.reserved",
                    {
                        "kazenai.economic.reservation_id": handle.reservation_id or "",
                        "kazenai.decision.id": handle.decision_id or "",
                    },
                )
                return handle
        except (BudgetExceeded, BudgetUnavailable):
            raise
        except BaseException as exc:
            if start:
                # No answer (a timeout, or the caller gave up): FinOps may have admitted
                # it in_flight. Nothing was dispatched.
                _abandon_admission(base=base, org_id=org_id, body=body, api_key=binding.get("finops_api_key"))
            if not isinstance(exc, Exception):
                raise
            if finops_reservation_fail_closed() or enforcement_fail_closed():
                if _is_unavailable(exc) and _allows_fail_open(base, org_id, binding):
                    return _fail_open_handle(
                        cid=cid, att=att, base=base, org_id=org_id, binding=binding, reason=type(exc).__name__
                    )
                raise BudgetUnavailable(f"Pre-call reservation unavailable: {exc}") from exc
            return ReservationHandle(reserved_cost_usd=0.0, call_id=cid, attempt=att, lifecycle=True)


async def reserve_budget_async(
    *,
    org_id: str,
    workspace_id: str,
    run_id: str,
    model: str = "",
    input_tokens: int = 1000,
    estimated_cost_usd: float | None = None,
    increment_step: bool = True,
    feature: str | None = None,
    call_id: str | None = None,
    attempt: int = 1,
    idempotency_key: str | None = None,
    business_subject_ref: str | None = None,
    feature_id: str | None = None,
    workflow_id: str | None = None,
    operation_id: str | None = None,
    attempt_id: str | None = None,
) -> Union[ReservationHandle, float]:
    """Async admission using native httpx I/O (no asyncio.to_thread + urlopen)."""
    import httpx

    from ..enforcement_owner import assert_sdk_may_reserve, bind_decision_refs, should_skip_sdk_reserve

    # Same single-enforcement-owner rule as the sync path.
    if should_skip_sdk_reserve():
        return _owner_noop_handle(call_id=call_id, attempt=attempt)

    assert_sdk_may_reserve()

    base = _finops_url()
    if not base:
        if enforcement_fail_closed():
            raise BudgetUnavailable(_NO_FINOPS_URL)
        return ReservationHandle(reserved_cost_usd=0.0) if _lifecycle_budget_enabled() else 0.0

    if _lifecycle_budget_enabled():
        handle = await _reserve_lifecycle_async(
            base=base,
            org_id=org_id,
            workspace_id=workspace_id,
            run_id=run_id,
            model=model,
            input_tokens=input_tokens,
            estimated_cost_usd=estimated_cost_usd,
            feature=feature,
            call_id=call_id,
            attempt=attempt,
            idempotency_key=idempotency_key,
            business_subject_ref=business_subject_ref,
            feature_id=feature_id,
            workflow_id=workflow_id,
            operation_id=operation_id,
            attempt_id=attempt_id,
        )
        if getattr(handle, "reservation_id", None) or getattr(handle, "decision_id", None):
            bind_decision_refs(
                decision_id=str(getattr(handle, "decision_id", "") or "") or None,
                reservation_id=str(handle.reservation_id or "") or None,
                call_id=str(getattr(handle, "call_id", "") or call_id or ""),
                attempt=int(getattr(handle, "attempt", None) or attempt or 1),
            )
        return handle

    body: dict[str, Any] = {
        "org_id": org_id,
        "workspace_id": workspace_id,
        "run_id": run_id,
        "reserve": True,
        "increment_step": increment_step,
        "model": model or None,
        "input_tokens": int(input_tokens),
    }
    if estimated_cost_usd is not None:
        body["estimated_cost_usd"] = float(estimated_cost_usd)
        body["projected_spend_usd"] = float(estimated_cost_usd)
    _apply_attribution(
        body,
        feature=feature,
        business_subject_ref=business_subject_ref,
        feature_id=feature_id,
        workflow_id=workflow_id,
        operation_id=operation_id,
        attempt_id=attempt_id,
    )
    timeout = httpx.Timeout(_reserve_timeout_s())
    try:
        async with _transport.async_session(timeout) as client:
            resp = await client.post(
                f"{base}/v1/budget/check",
                content=json.dumps({k: v for k, v in body.items() if v is not None}),
                headers=_finops_headers(org_id),
            )
            if resp.status_code == 402:
                try:
                    reason = _denial_reason(resp.json(), "reason", "detail")
                except Exception:
                    reason = "budget exhausted"
                raise BudgetExceeded(f"Pre-call reservation denied: {reason}")
            if resp.status_code >= 400:
                if finops_reservation_fail_closed():
                    raise BudgetUnavailable(f"Pre-call reservation HTTP {resp.status_code}")
                return 0.0
            payload = resp.json() if resp.content else {}
            reserved = float(payload.get("estimated_cost_usd") or 0.0)
            decision_id = str(payload.get("decision_id") or "") or None
            reservation_id = str(payload.get("reservation_id") or "") or None
            if decision_id or reservation_id:
                bind_decision_refs(
                    decision_id=decision_id,
                    reservation_id=reservation_id,
                    call_id=call_id,
                    attempt=attempt,
                )
            return reserved
    except (BudgetExceeded, BudgetUnavailable):
        raise
    except Exception as exc:
        if finops_reservation_fail_closed() or enforcement_fail_closed():
            raise BudgetUnavailable(f"Pre-call reservation unavailable: {exc}") from exc
        return 0.0


def _finops_result_ack(payload: dict[str, Any] | None, *, event: str) -> bool:
    """True only when FinOps acknowledges the intended lifecycle transition.

    HTTP 200 with ``result=pending`` is *not* a settlement acknowledgment.
    Accepts both ``result`` (canonical) and legacy ``status`` during migration.
    """
    if not isinstance(payload, dict):
        return False
    code = str(payload.get("result") or payload.get("status") or "").strip().lower()
    if event in {"usage_known"}:
        return code in {"applied", "duplicate"}
    if event in {"provider_started", "cancel_before_call", "admission_abandoned", "outcome_unknown", "replay_pending"}:
        # pending is a valid durable mark for outcome_unknown / replay_pending.
        if event in {"outcome_unknown", "replay_pending"}:
            return code in {"applied", "duplicate", "pending"}
        return code in {"applied", "duplicate"}
    return code in {"applied", "duplicate"}


def _journal_settle_intent(
    payload: dict[str, Any],
    *,
    base: str,
    org_id: str,
    api_key: str | None,
    error: str = "pre_send",
) -> tuple[str, str]:
    """Journal exact settle intent before delivery. Returns (path, fingerprint)."""
    from kazenai.spine.settle_queue import intent_fingerprint, journal_settle_intent

    fp = intent_fingerprint(payload, org_id=org_id, base_url=base)
    path = journal_settle_intent(
        payload,
        error=error,
        base_url=base,
        org_id=org_id,
        api_key=None,  # never persist credentials in the spool
        persist_api_key=False,
    )
    return path, fp


def _ack_settle_intent(path: str | None, fingerprint: str | None) -> None:
    if not path or not fingerprint:
        return
    try:
        from kazenai.spine.settle_queue import get_settle_queue

        get_settle_queue().ack(path, fingerprint=fingerprint)
    except Exception:
        _log.debug("settle intent ack failed", exc_info=True)


def _release_settle_intent(path: str | None, fingerprint: str | None) -> None:
    """The send finished without an ack: hand the journaled record to the flusher now."""
    if not path or not fingerprint:
        return
    try:
        from kazenai.spine.settle_queue import get_settle_queue

        get_settle_queue().release(path, fingerprint=fingerprint)
    except Exception:
        _log.debug("settle intent release failed", exc_info=True)


def _enqueue_settle_intent(
    payload: dict[str, Any],
    *,
    base: str,
    org_id: str,
    api_key: str | None,
    error: str,
) -> None:
    """Fallback enqueue when pre-send journal was skipped."""
    try:
        _journal_settle_intent(
            payload, base=base, org_id=org_id, api_key=api_key, error=error
        )
    except Exception:
        _log.debug("settle intent enqueue failed", exc_info=True)


# --- Background settles and abandoned admissions (SDK 1.2.4) -----------------------
#
# A usage_known settle never weakens the limit: until it lands, FinOps holds the
# reserved amount. So by default it leaves the call's path. The intent is journaled to
# disk first, as before, then sent by a small pool of daemon threads; a send that
# fails is handed to the settle flusher, which retries it. At exit the pool gets a
# short, bounded wait (KAZENAI_SETTLE_EXIT_WAIT_S, default 2); anything left stays in
# the journal for the flusher. KAZENAI_SETTLE_IN_BACKGROUND=0 keeps settles inline.

_OFF_VALUES = frozenset({"0", "false", "no", "off"})
_ABANDON_DELAYS_S = (2.0, 10.0, 30.0)


def settle_in_background() -> bool:
    return os.getenv("KAZENAI_SETTLE_IN_BACKGROUND", "1").strip().lower() not in _OFF_VALUES


class _BackgroundSender:
    """Daemon worker threads with a countable backlog (so exit can wait for it)."""

    def __init__(self, *, name: str, workers: int) -> None:
        import queue

        self._queue: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._pending = 0
        self._idle = threading.Condition()
        for i in range(max(1, workers)):
            threading.Thread(target=self._run, name=f"{name}-{i}", daemon=True).start()

    def submit(self, job: Callable[[], None]) -> None:
        with self._idle:
            self._pending += 1
        self._queue.put(job)

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                job()
            except Exception:
                _log.debug("background lifecycle job failed", exc_info=True)
            finally:
                with self._idle:
                    self._pending -= 1
                    self._idle.notify_all()

    def drain(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._idle:
            while self._pending:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._idle.wait(left)
        return True


_SENDERS: dict[str, _BackgroundSender] = {}
_SENDERS_PID = 0
_SENDERS_LOCK = threading.Lock()


def _sender(name: str, workers: int) -> _BackgroundSender:
    global _SENDERS_PID
    with _SENDERS_LOCK:
        if _SENDERS_PID != os.getpid():  # a forked child starts its own threads
            _SENDERS.clear()
            _SENDERS_PID = os.getpid()
            import atexit

            atexit.register(_drain_at_exit)
        sender = _SENDERS.get(name)
        if sender is None:
            sender = _SENDERS[name] = _BackgroundSender(name=name, workers=workers)
        return sender


def _settle_sender() -> _BackgroundSender:
    try:
        workers = int(os.getenv("KAZENAI_SETTLE_BACKGROUND_WORKERS", "4") or "4")
    except ValueError:
        workers = 4
    return _sender("kazenai-settle", workers)


def drain_settlements(timeout_s: float = 5.0) -> bool:
    """Wait up to ``timeout_s`` for background settles to be sent. True when none is left.

    For short-lived processes (serverless handlers): call before returning. What is
    not sent in time stays journaled, and the settle flusher sends it later."""
    with _SENDERS_LOCK:
        senders = list(_SENDERS.values()) if _SENDERS_PID == os.getpid() else []
    deadline = time.monotonic() + max(0.0, timeout_s)
    done = True
    for sender in senders:
        done = sender.drain(max(0.0, deadline - time.monotonic())) and done
    return done


def _drain_at_exit() -> None:
    try:
        wait = float(os.getenv("KAZENAI_SETTLE_EXIT_WAIT_S", "2") or "2")
    except ValueError:
        wait = 2.0
    drain_settlements(wait)


def _settle_in_background(
    base: str,
    org_id: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout_s: float = 2.0,
) -> bool:
    """Journal ``payload`` and send it from the background pool. False when the
    journal can't be written (the caller then sends inline, as before)."""
    try:
        journal_path, journal_fp = _journal_settle_intent(
            payload, base=base, org_id=org_id, api_key=api_key, error="pre_send"
        )
    except Exception:
        _log.debug("settle journal failed; sending inline", exc_info=True)
        return False

    def send() -> None:
        acked = False
        try:
            acked = _post_settle_sync(
                base,
                org_id,
                payload,
                timeout_s=timeout_s,
                api_key=api_key,
                enqueue_on_failure=False,
                journal_before_send=False,
            )
        finally:
            if acked:
                _ack_settle_intent(journal_path, journal_fp)
            else:
                # Due now for the flusher, which retries until FinOps acknowledges it.
                _release_settle_intent(journal_path, journal_fp)
                try:
                    from kazenai.spine.settle_queue import _ensure_auto_flush

                    _ensure_auto_flush()
                except Exception:
                    _log.debug("settle flusher start failed", exc_info=True)

    _settle_sender().submit(send)
    return True


def _abandon_admission(*, base: str, org_id: str, body: Mapping[str, Any], api_key: str | None) -> None:
    """The reserve answer never arrived, so nothing was dispatched. If FinOps did admit
    it with start_on_admit, its hold is in_flight: replay the reserve with the same
    idempotency key (a lost answer is recovered by repeating the same operation) to get
    the reservation and its capability, then release it with admission_abandoned. Background, with
    a few spaced attempts; if none lands, recovery keeps the hold as outcome unknown."""
    import random

    frozen = json.dumps(dict(body)).encode("utf-8")
    call_id = str(body.get("call_id") or "")
    attempt = int(body.get("attempt") or 1)

    def abandon() -> None:
        for delay in _ABANDON_DELAYS_S:
            time.sleep(delay * (0.5 + random.random()))
            req = urllib.request.Request(
                f"{base}/v1/budget/reserve",
                data=frozen,
                headers=_finops_headers(org_id, api_key=api_key),
                method="POST",
            )
            try:
                with _transport.urlopen(req, timeout=_reserve_timeout_s()) as resp:
                    payload = json.loads(resp.read().decode("utf-8") or "{}")
            except urllib.error.HTTPError as exc:
                if 400 <= int(exc.code or 0) < 500 and int(exc.code or 0) not in (408, 429):
                    return  # refused, or a different payload under this key: nothing is held
                continue
            except Exception:
                continue
            if not isinstance(payload, dict) or payload.get("allowed") is False:
                return
            reservation_id = str(payload.get("reservation_id") or "")
            capability = str(payload.get("settlement_capability") or "")
            state = str(payload.get("state") or "")
            event = {"in_flight": "admission_abandoned", "reserved": "cancel_before_call"}.get(state)
            if not (reservation_id and capability and event):
                return
            settle = build_settle_payload(
                reservation_id=reservation_id,
                call_id=str(payload.get("call_id") or call_id),
                attempt=int(payload.get("attempt") or attempt),
                org_id=org_id,
                event=event,
                settlement_capability=capability,
            )
            # Journaled before the send: the flusher retries it if this fails.
            _post_settle_sync(base, org_id, settle, timeout_s=_reserve_timeout_s(), api_key=api_key)
            return

    _sender("kazenai-abandon", 2).submit(abandon)


class SettleRejected(Exception):
    """FinOps refused a settle body for good; sending it again cannot succeed."""

    def __init__(self, status: int, error_code: str) -> None:
        super().__init__(f"settle rejected: HTTP {status} {error_code}")
        self.status = status
        self.error_code = error_code


class SettleRetry(Exception):
    """A settle POST should be tried again after ``retry_after_s`` seconds."""

    def __init__(self, status: int, retry_after_s: float | None = None) -> None:
        super().__init__(f"settle retry: HTTP {status}")
        self.status = status
        self.retry_after_s = retry_after_s


# A 409 with these codes means FinOps already holds a different intent for the key.
_PERMANENT_SETTLE_CONFLICTS = frozenset({"idempotency_payload_mismatch"})


def _retry_after_seconds(exc: urllib.error.HTTPError, *, cap_s: float = 300.0) -> float | None:
    """Read Retry-After as delay seconds. HTTP dates and values above the cap are bounded."""
    headers = getattr(exc, "headers", None)
    raw = ""
    if headers is not None:
        raw = str(headers.get("Retry-After") or "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        seconds = _http_date_delay_seconds(raw)
        if seconds is None:
            return None
    if seconds < 0:
        return None
    return min(cap_s, seconds)


def _http_date_delay_seconds(raw: str) -> float | None:
    """Seconds until an HTTP-date Retry-After. Unparseable dates are ignored."""
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (when - datetime.now(timezone.utc)).total_seconds()


def _permanent_settle_rejection(exc: urllib.error.HTTPError) -> SettleRejected | None:
    """Permanent 4xx, except 408 and 429, which the caller retries.

    The reason is the error code only. The response body is not kept.
    """
    status = int(getattr(exc, "code", 0) or 0)
    if status in (408, 429) or not (400 <= status < 500):
        return None
    try:
        parsed = json.loads(exc.read().decode("utf-8") or "{}")
    except Exception:
        parsed = {}
    detail = parsed.get("detail") if isinstance(parsed, dict) else None
    code = str((detail or {}).get("error_code") or "") if isinstance(detail, dict) else ""
    if status == 409 and code not in _PERMANENT_SETTLE_CONFLICTS:
        code = code or "http_409"
    return SettleRejected(status, code or f"http_{status}")


def _post_settle_sync(
    base: str,
    org_id: str,
    payload: dict[str, Any],
    *,
    timeout_s: float,
    api_key: str | None = None,
    enqueue_on_failure: bool = True,
    journal_before_send: bool = True,
    raise_on_permanent: bool = False,
) -> bool:
    """POST one settle body. ``raise_on_permanent`` lets recovery tell a final
    refusal (``SettleRejected``) apart from a failure worth retrying."""
    event = str(payload.get("event") or "")
    from kazenai.otel import build_control_attributes, control_span, link_recovery_span

    attrs = build_control_attributes(
        call_id=str(payload.get("call_id") or "") or None,
        attempt=int(payload.get("attempt") or 0) or None,
        reservation_id=str(payload.get("reservation_id") or "") or None,
        settled_usd_micros=(
            int(payload["actual_usd_micros"])
            if payload.get("actual_usd_micros") is not None
            else None
        ),
        economic_state=event or "settle",
        decision_result=event or None,
    )
    span_cm: Any
    if event in {"outcome_unknown", "replay_pending"}:
        # Prefer linked recovery when the handle carried original span IDs.
        linked_trace = str(payload.get("trace_id") or "") or None
        linked_span = str(payload.get("span_id") or "") or None
        span_cm = link_recovery_span(
            "kazenai.recovery",
            linked_trace_id=linked_trace,
            linked_span_id=linked_span,
            attributes=attrs,
        )
    else:
        span_cm = control_span("kazenai.settlement", kind="client", attributes=attrs)

    journal_path: str | None = None
    journal_fp: str | None = None
    if journal_before_send and enqueue_on_failure:
        # Exact intent must survive process death during the send window.
        try:
            journal_path, journal_fp = _journal_settle_intent(
                payload, base=base, org_id=org_id, api_key=api_key, error="pre_send"
            )
        except Exception as exc:
            _log.error("settle intent journal failed before send: %s", exc)
            raise

    acked = False
    try:
        # Build/inject headers *inside* the settlement span so traceparent
        # parentage matches the active client span.
        with span_cm:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/v1/budget/settle",
                data=body,
                headers=_finops_headers(org_id, api_key=api_key),
                method="POST",
            )
            with _transport.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read() if hasattr(resp, "read") else b"{}"
                try:
                    parsed = json.loads(raw.decode("utf-8") or "{}")
                except Exception:
                    parsed = {}
                if not isinstance(parsed, dict):
                    parsed = {}
                ack = _finops_result_ack(parsed, event=event)
                if ack:
                    _ack_settle_intent(journal_path, journal_fp)
                    acked = True
                elif enqueue_on_failure and not journal_path:
                    code = str(parsed.get("result") or parsed.get("status") or "unacked")
                    _enqueue_settle_intent(
                        payload,
                        base=base,
                        org_id=org_id,
                        api_key=api_key,
                        error=f"result_{code}",
                    )
                return ack
    except urllib.error.HTTPError as exc:
        rejection = _permanent_settle_rejection(exc) if raise_on_permanent else None
        if rejection is not None:
            raise rejection from exc
        status = int(getattr(exc, "code", 0) or 0)
        if raise_on_permanent and (status in (408, 429) or status >= 500):
            raise SettleRetry(status, _retry_after_seconds(exc)) from exc
        _log.debug("lifecycle settle %s failed", event, exc_info=True)
        if enqueue_on_failure and not journal_path:
            _enqueue_settle_intent(
                payload,
                base=base,
                org_id=org_id,
                api_key=api_key,
                error=f"http_{getattr(exc, 'code', 0)}",
            )
        return False
    except Exception:
        _log.debug("lifecycle settle %s failed", event, exc_info=True)
        if enqueue_on_failure and not journal_path:
            _enqueue_settle_intent(
                payload,
                base=base,
                org_id=org_id,
                api_key=api_key,
                error="transport_error",
            )
        return False
    finally:
        if journal_path and not acked:
            _release_settle_intent(journal_path, journal_fp)


def reconcile_budget(
    *,
    org_id: str,
    workspace_id: str,
    run_id: str,
    reserved_cost_usd: float | ReservationHandle = 0.0,
    actual_cost_usd: float,
    feature: str | None = None,
    reservation: ReservationHandle | None = None,
) -> bool:
    """Post-call settle. Returns True only when FinOps acknowledges settlement.

    Lifecycle/Control uses ``/v1/budget/settle`` synchronously so stream finalize
    can distinguish local completion from durable financial ack. Legacy uses
    ``/reconcile``.
    """
    handle = reservation if isinstance(reservation, ReservationHandle) else None
    if isinstance(reserved_cost_usd, ReservationHandle):
        handle = reserved_cost_usd
        reserved_f = float(handle.reserved_cost_usd)
    else:
        reserved_f = float(reserved_cost_usd)

    # Prefer frozen admit-time binding over live env.
    base = handle.settlement_base_url() if handle is not None else _finops_url()
    settle_org = handle.settlement_org_id(org_id) if handle is not None else org_id
    settle_key = handle.settlement_api_key() if handle is not None else None

    use_lifecycle = bool(
        (handle and handle.lifecycle and handle.reservation_id)
        or _lifecycle_budget_enabled()
    )
    if not base:
        return False
    if handle is not None and handle.fail_open:
        # Ran under the organization's fail-open setting: no reservation to settle.
        return False
    if use_lifecycle and not (handle and handle.reservation_id):
        _log.warning(
            "lifecycle settle skipped: missing reservation_id (refusing legacy reconcile in Control)"
        )
        return False
    if not use_lifecycle and not run_id:
        return False

    if use_lifecycle and handle is not None and handle.reservation_id:
        # provider_started must already have been recorded before dispatch.
        # Reconcile only settles known usage; never invents a second start.
        actual_micros = _usd_to_micros_ceil(float(actual_cost_usd))
        if not handle.settlement_capability:
            raise BudgetUnavailable("lifecycle reservation has no settlement capability")
        payload = build_settle_payload(
            reservation_id=handle.reservation_id,
            call_id=handle.call_id or f"call_{run_id}",
            attempt=int(handle.attempt or 1),
            org_id=settle_org,
            event="usage_known",
            actual_usd_micros=actual_micros,
            settlement_capability=handle.settlement_capability,
            usage_evidence=_handle_settlement_evidence(handle),
        )
        if settle_in_background() and _settle_in_background(base, settle_org, payload, api_key=settle_key):
            return True  # journaled; sent off the call's path (FinOps holds the reserve until then)
        return _post_settle_sync(
            base, settle_org, payload, timeout_s=2.0, api_key=settle_key
        )

    payload = {
        "org_id": org_id,
        "workspace_id": workspace_id,
        "run_id": run_id,
        "reserved_cost_usd": reserved_f,
        "actual_cost_usd": float(actual_cost_usd),
    }
    _apply_feature(payload, feature)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/budget/reconcile",
        data=body,
        headers=_finops_headers(org_id),
        method="POST",
    )
    try:
        with _transport.urlopen(req, timeout=2.0):
            return True
    except Exception:
        _log.debug("legacy reconcile failed", exc_info=True)
        return False


async def reconcile_budget_async(
    *,
    org_id: str,
    workspace_id: str,
    run_id: str,
    reserved_cost_usd: float | ReservationHandle = 0.0,
    actual_cost_usd: float,
    feature: str | None = None,
    reservation: ReservationHandle | None = None,
) -> bool:
    """Native async post-call settle (httpx)."""
    import httpx

    handle = reservation if isinstance(reservation, ReservationHandle) else None
    if isinstance(reserved_cost_usd, ReservationHandle):
        handle = reserved_cost_usd
        reserved_f = float(handle.reserved_cost_usd)
    else:
        reserved_f = float(reserved_cost_usd)

    base = handle.settlement_base_url() if handle is not None else _finops_url()
    settle_org = handle.settlement_org_id(org_id) if handle is not None else org_id
    settle_key = handle.settlement_api_key() if handle is not None else None

    use_lifecycle = bool(
        (handle and handle.lifecycle and handle.reservation_id)
        or _lifecycle_budget_enabled()
    )
    if not base:
        return False
    if handle is not None and handle.fail_open:
        # Ran under the organization's fail-open setting: no reservation to settle.
        return False
    if use_lifecycle and not (handle and handle.reservation_id):
        _log.warning(
            "lifecycle settle skipped: missing reservation_id (refusing legacy reconcile in Control)"
        )
        return False
    if not use_lifecycle and not run_id:
        return False

    timeout = httpx.Timeout(2.0)
    journal_path: str | None = None
    journal_fp: str | None = None
    lifecycle_payload: dict[str, Any] | None = None
    try:
        async with _transport.async_session(timeout) as client:
            if use_lifecycle and handle is not None and handle.reservation_id:
                # provider_started must already have been recorded before dispatch.
                actual_micros = _usd_to_micros_ceil(float(actual_cost_usd))
                if not handle.settlement_capability:
                    raise BudgetUnavailable("lifecycle reservation has no settlement capability")
                payload = build_settle_payload(
                    reservation_id=handle.reservation_id,
                    call_id=handle.call_id or f"call_{run_id}",
                    attempt=int(handle.attempt or 1),
                    org_id=settle_org,
                    event="usage_known",
                    actual_usd_micros=actual_micros,
                    settlement_capability=handle.settlement_capability,
                    usage_evidence=_handle_settlement_evidence(handle),
                )
                lifecycle_payload = payload
                if settle_in_background() and _settle_in_background(
                    base, settle_org, payload, api_key=settle_key
                ):
                    # Journaled; sent off the call's path (FinOps holds the reserve until then).
                    return True
                # Journal before await so CancelledError / ConnectError keep intent.
                journal_path, journal_fp = _journal_settle_intent(
                    payload,
                    base=base,
                    org_id=settle_org,
                    api_key=settle_key,
                    error="pre_send",
                )
                from kazenai.otel import build_control_attributes, control_span

                with control_span(
                    "kazenai.settlement",
                    kind="client",
                    attributes=build_control_attributes(
                        call_id=payload.get("call_id"),
                        attempt=int(payload.get("attempt") or 0) or None,
                        reservation_id=payload.get("reservation_id"),
                        settled_usd_micros=actual_micros,
                        economic_state="usage_known",
                    ),
                ):
                    resp = await client.post(
                        f"{base}/v1/budget/settle",
                        content=json.dumps(payload),
                        headers=_finops_headers(settle_org, api_key=settle_key),
                    )
                if resp.status_code >= 400:
                    _log.debug(
                        "lifecycle settle usage_known failed HTTP %s",
                        resp.status_code,
                    )
                    _release_settle_intent(journal_path, journal_fp)
                    return False
                try:
                    parsed = resp.json()
                except Exception:
                    parsed = {}
                if not isinstance(parsed, dict):
                    parsed = {}
                ack = _finops_result_ack(parsed, event="usage_known")
                if ack:
                    _ack_settle_intent(journal_path, journal_fp)
                else:
                    _release_settle_intent(journal_path, journal_fp)
                return ack

            payload = {
                "org_id": org_id,
                "workspace_id": workspace_id,
                "run_id": run_id,
                "reserved_cost_usd": reserved_f,
                "actual_cost_usd": float(actual_cost_usd),
            }
            _apply_feature(payload, feature)
            resp = await client.post(
                f"{base}/v1/budget/reconcile",
                content=json.dumps(payload),
                headers=_finops_headers(org_id),
            )
            return resp.status_code < 400
    except BaseException as exc:
        # Preserve CancelledError after journaling; intent must survive.
        import asyncio as _asyncio

        if lifecycle_payload is not None and journal_path is None:
            try:
                _journal_settle_intent(
                    lifecycle_payload,
                    base=base,
                    org_id=settle_org,
                    api_key=settle_key,
                    error="transport_or_cancel",
                )
            except Exception:
                _log.debug("async settle journal on failure failed", exc_info=True)
        else:
            _release_settle_intent(journal_path, journal_fp)
        if isinstance(exc, (_asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            raise
        _log.debug("async reconcile failed", exc_info=True)
        return False


def signal_reservation_event(
    *,
    org_id: str,
    run_id: str,
    reserved_cost_usd: float | ReservationHandle,
    event: str,
    actual_cost_usd: float | None = None,
    required: bool = False,
) -> bool:
    """Synchronously advance one lifecycle reservation.

    Streaming calls use this at the provider-dispatch boundary so an abandoned
    or failed stream cannot later expire as though the provider was never
    called.  Legacy float reservations have no lifecycle to advance and are a
    successful no-op.
    """
    if not isinstance(reserved_cost_usd, ReservationHandle):
        return True
    handle = reserved_cost_usd
    if not (handle.lifecycle and handle.reservation_id):
        return True

    allowed_events = {
        "provider_started",
        "usage_known",
        "outcome_unknown",
        "cancel_before_call",
        "replay_pending",
    }
    if event not in allowed_events:
        raise ValueError(f"unsupported reservation lifecycle event: {event}")
    if event == "usage_known" and actual_cost_usd is None:
        raise ValueError("actual_cost_usd is required for usage_known")
    if event == "provider_started" and handle.started_on_admit:
        return True  # FinOps recorded it at admission (start_on_admit)

    base = handle.settlement_base_url()
    settle_org = handle.settlement_org_id(org_id)
    settle_key = handle.settlement_api_key()
    if not base:
        if required:
            raise BudgetUnavailable("FinOps URL not configured for reservation lifecycle")
        return False

    actual_micros = (
        _usd_to_micros_ceil(float(actual_cost_usd or 0.0))
        if event == "usage_known"
        else None
    )
    if not handle.settlement_capability:
        raise BudgetUnavailable("lifecycle reservation has no settlement capability")
    payload = build_settle_payload(
        reservation_id=handle.reservation_id,
        call_id=handle.call_id or f"call_{run_id}",
        attempt=int(handle.attempt or 1),
        org_id=settle_org,
        event=event,
        actual_usd_micros=actual_micros,
        settlement_capability=handle.settlement_capability,
        usage_evidence=_handle_settlement_evidence(handle),
    )
    if (
        event == "usage_known"
        and not required
        and settle_in_background()
        and _settle_in_background(base, settle_org, payload, api_key=settle_key, timeout_s=_reserve_timeout_s())
    ):
        return True
    if not _post_settle_sync(
        base, settle_org, payload, timeout_s=_reserve_timeout_s(), api_key=settle_key
    ):
        if required:
            raise BudgetUnavailable(
                f"reservation lifecycle {event} unavailable"
            )
        return False
    return True


async def signal_reservation_event_async(
    *,
    org_id: str,
    run_id: str,
    reserved_cost_usd: float | ReservationHandle,
    event: str,
    actual_cost_usd: float | None = None,
    required: bool = False,
) -> bool:
    """Native async lifecycle advance (httpx)."""
    import httpx

    if not isinstance(reserved_cost_usd, ReservationHandle):
        return True
    handle = reserved_cost_usd
    if not (handle.lifecycle and handle.reservation_id):
        return True

    allowed_events = {
        "provider_started",
        "usage_known",
        "outcome_unknown",
        "cancel_before_call",
        "replay_pending",
    }
    if event not in allowed_events:
        raise ValueError(f"unsupported reservation lifecycle event: {event}")
    if event == "usage_known" and actual_cost_usd is None:
        raise ValueError("actual_cost_usd is required for usage_known")
    if event == "provider_started" and handle.started_on_admit:
        return True  # FinOps recorded it at admission (start_on_admit)

    base = handle.settlement_base_url()
    settle_org = handle.settlement_org_id(org_id)
    settle_key = handle.settlement_api_key()
    if not base:
        if required:
            raise BudgetUnavailable("FinOps URL not configured for reservation lifecycle")
        return False

    actual_micros = (
        _usd_to_micros_ceil(float(actual_cost_usd or 0.0))
        if event == "usage_known"
        else None
    )
    if not handle.settlement_capability:
        raise BudgetUnavailable("lifecycle reservation has no settlement capability")
    payload = build_settle_payload(
        reservation_id=handle.reservation_id,
        call_id=handle.call_id or f"call_{run_id}",
        attempt=int(handle.attempt or 1),
        org_id=settle_org,
        event=event,
        actual_usd_micros=actual_micros,
        settlement_capability=handle.settlement_capability,
        usage_evidence=_handle_settlement_evidence(handle),
    )
    if (
        event == "usage_known"
        and not required
        and settle_in_background()
        and _settle_in_background(base, settle_org, payload, api_key=settle_key, timeout_s=_reserve_timeout_s())
    ):
        return True
    journal_path: str | None = None
    journal_fp: str | None = None
    try:
        # Journal before await so CancelledError / ConnectError keep intent.
        journal_path, journal_fp = _journal_settle_intent(
            payload,
            base=base,
            org_id=settle_org,
            api_key=settle_key,
            error="pre_send",
        )
        async with _transport.async_session(httpx.Timeout(_reserve_timeout_s())) as client:
            resp = await client.post(
                f"{base}/v1/budget/settle",
                content=json.dumps(payload),
                headers=_finops_headers(settle_org, api_key=settle_key),
            )
            if resp.status_code >= 400:
                _release_settle_intent(journal_path, journal_fp)
                if required:
                    raise BudgetUnavailable(
                        f"reservation lifecycle {event} failed with HTTP {resp.status_code}"
                    )
                _log.debug(
                    "reservation lifecycle %s failed HTTP %s", event, resp.status_code
                )
                return False
            try:
                parsed = resp.json()
            except Exception:
                parsed = {}
            if not isinstance(parsed, dict):
                parsed = {}
            ack = _finops_result_ack(parsed, event=event)
            if ack:
                _ack_settle_intent(journal_path, journal_fp)
            else:
                _release_settle_intent(journal_path, journal_fp)
            if not ack and required:
                raise BudgetUnavailable(
                    f"reservation lifecycle {event} not acknowledged "
                    f"(result={parsed.get('result') or parsed.get('status')!r})"
                )
            return ack
    except BudgetUnavailable:
        raise
    except BaseException as exc:
        import asyncio as _asyncio

        if journal_path is None:
            try:
                _journal_settle_intent(
                    payload,
                    base=base,
                    org_id=settle_org,
                    api_key=settle_key,
                    error="transport_or_cancel",
                )
            except Exception:
                _log.debug("async lifecycle journal on failure failed", exc_info=True)
        else:
            _release_settle_intent(journal_path, journal_fp)
        if isinstance(exc, (_asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            raise
        if required:
            raise BudgetUnavailable(
                f"reservation lifecycle {event} unavailable"
            ) from exc
        _log.debug("reservation lifecycle %s failed", event, exc_info=True)
        return False


def flush_pending_settlements(
    *,
    default_base_url: str = "",
    default_api_key: str | None = None,
    timeout_s: float = 2.0,
) -> dict[str, int]:
    """Public SDK entry to redeliver durable settle intents after restart."""
    from kazenai.spine.settle_queue import flush_pending_settlements as _flush

    return _flush(
        default_base_url=default_base_url or _finops_url(),
        default_api_key=default_api_key,
        timeout_s=timeout_s,
    )


def _resolve_context(
    *,
    org_id: str,
    workspace_id: str,
    run_id: str,
    agent_id: str,
    project_id: str | None,
) -> tuple[str, str, str, str, str | None, str | None]:
    ctx = get_current_context()
    if ctx is not None:
        return (
            ctx.org_id,
            ctx.workspace_id,
            ctx.run_id,
            ctx.agent_id,
            ctx.project_id,
            ctx.step_id,
        )
    return org_id, workspace_id, run_id, agent_id, project_id or "default", None


# --- guarded calls --------------------------------------------------------------
#
# One lifecycle for every guarded call, the same one ``monitor()`` follows:
#   reserve -> provider_started (before dispatch) -> provider call ->
#   usage_known (exact cost) | usage_known $0 (definitive provider refusal) |
#   outcome_unknown (error, cancellation or no usage: the hold stays for reconciliation).
# Lifecycle signalling after the call is best effort: the settle journal redelivers
# what does not land, and the provider result (or error) is always returned.


def _guard_sdk_settles(reserved: Any) -> bool:
    """True when this call owns a lifecycle reservation it must advance and settle.

    A gateway-owned (noop) handle, a fail-open handle or a local handle without a
    reservation has nothing for the SDK to settle.
    """
    return (
        isinstance(reserved, ReservationHandle)
        and bool(reserved.lifecycle and reserved.reservation_id and reserved.settlement_capability)
        and not reserved.fail_open
    )


def _guard_legacy(reserved: Any) -> bool:
    """Legacy ``/v1/budget/check`` reservations are plain floats."""
    return not isinstance(reserved, ReservationHandle)


def _usage_total_tokens(resp: Any) -> int | None:
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return None
    total = usage.get("total_tokens") if isinstance(usage, dict) else getattr(usage, "total_tokens", None)
    try:
        return int(total) if total is not None else None
    except (TypeError, ValueError):
        return None


def _guard_llm_price(model: str, resp: Any) -> tuple[int | None, float | None]:
    """Tokens and cost; cost is None when the provider reported no usage (never a false $0)."""
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return None, None
    return _extract_usage_cost(model, resp)


def _guard_signal(*, org_id: str, run_id: str, reserved: Any, event: str, actual_cost_usd: float | None = None) -> None:
    try:
        signal_reservation_event(
            org_id=org_id,
            run_id=run_id,
            reserved_cost_usd=reserved,
            event=event,
            actual_cost_usd=actual_cost_usd,
        )
    except Exception:
        _log.warning("guarded call: reservation %s not recorded", event, exc_info=True)


async def _guard_signal_async(
    *, org_id: str, run_id: str, reserved: Any, event: str, actual_cost_usd: float | None = None
) -> None:
    try:
        await signal_reservation_event_async(
            org_id=org_id,
            run_id=run_id,
            reserved_cost_usd=reserved,
            event=event,
            actual_cost_usd=actual_cost_usd,
        )
    except Exception:
        _log.warning("guarded call: reservation %s not recorded", event, exc_info=True)


def _guard_start(*, org_id: str, run_id: str, reserved: Any) -> None:
    """Record provider_started before dispatch; refuse the call when it can't be recorded."""
    if not _guard_sdk_settles(reserved):
        return
    try:
        signal_reservation_event(
            org_id=org_id,
            run_id=run_id,
            reserved_cost_usd=reserved,
            event="provider_started",
            required=finops_reservation_fail_closed(),
        )
    except BaseException:
        # The provider was not called: give the reservation back.
        _guard_signal(org_id=org_id, run_id=run_id, reserved=reserved, event="cancel_before_call")
        raise


async def _guard_start_async(*, org_id: str, run_id: str, reserved: Any) -> None:
    if not _guard_sdk_settles(reserved):
        return
    try:
        await signal_reservation_event_async(
            org_id=org_id,
            run_id=run_id,
            reserved_cost_usd=reserved,
            event="provider_started",
            required=finops_reservation_fail_closed(),
        )
    except BaseException:
        await _guard_signal_async(org_id=org_id, run_id=run_id, reserved=reserved, event="cancel_before_call")
        raise


def _guard_rejected(exc: BaseException) -> bool:
    from ..provider_errors import is_definitive_provider_rejection

    return isinstance(exc, Exception) and is_definitive_provider_rejection(exc)


def _guard_legacy_reconcile(
    *, org_id: str, workspace_id: str, run_id: str, reserved: Any, actual_cost_usd: float, feature: str
) -> None:
    try:
        reconcile_budget(
            org_id=org_id,
            workspace_id=workspace_id,
            run_id=run_id,
            reserved_cost_usd=reserved,
            actual_cost_usd=actual_cost_usd,
            feature=feature,
        )
    except Exception:
        _log.warning("guarded call: legacy reconcile failed", exc_info=True)


async def _guard_legacy_reconcile_async(
    *, org_id: str, workspace_id: str, run_id: str, reserved: Any, actual_cost_usd: float, feature: str
) -> None:
    try:
        await reconcile_budget_async(
            org_id=org_id,
            workspace_id=workspace_id,
            run_id=run_id,
            reserved_cost_usd=reserved,
            actual_cost_usd=actual_cost_usd,
            feature=feature,
        )
    except Exception:
        _log.warning("guarded call: legacy reconcile failed", exc_info=True)


def _guard_failed(*, exc: BaseException, org_id: str, workspace_id: str, run_id: str, reserved: Any, feature: str) -> None:
    """After a provider error or cancellation. A definitive refusal settles $0;
    anything else may have been billed, so the hold stays pending."""
    rejected = _guard_rejected(exc)
    if _guard_sdk_settles(reserved):
        if rejected:
            _guard_signal(org_id=org_id, run_id=run_id, reserved=reserved, event="usage_known", actual_cost_usd=0.0)
        else:
            _guard_signal(org_id=org_id, run_id=run_id, reserved=reserved, event="outcome_unknown")
    elif _guard_legacy(reserved) and rejected:
        _guard_legacy_reconcile(
            org_id=org_id, workspace_id=workspace_id, run_id=run_id, reserved=reserved, actual_cost_usd=0.0, feature=feature
        )


async def _guard_failed_async(
    *, exc: BaseException, org_id: str, workspace_id: str, run_id: str, reserved: Any, feature: str
) -> None:
    rejected = _guard_rejected(exc)
    if _guard_sdk_settles(reserved):
        if rejected:
            await _guard_signal_async(org_id=org_id, run_id=run_id, reserved=reserved, event="usage_known", actual_cost_usd=0.0)
        else:
            await _guard_signal_async(org_id=org_id, run_id=run_id, reserved=reserved, event="outcome_unknown")
    elif _guard_legacy(reserved) and rejected:
        await _guard_legacy_reconcile_async(
            org_id=org_id, workspace_id=workspace_id, run_id=run_id, reserved=reserved, actual_cost_usd=0.0, feature=feature
        )


def _guard_settle(
    *, org_id: str, workspace_id: str, run_id: str, reserved: Any, actual_cost_usd: float | None, feature: str
) -> None:
    """One settlement per call, with the exact cost."""
    if _guard_sdk_settles(reserved):
        if actual_cost_usd is None:
            _guard_signal(org_id=org_id, run_id=run_id, reserved=reserved, event="outcome_unknown")
            return
        try:
            settled = reconcile_budget(
                org_id=org_id,
                workspace_id=workspace_id,
                run_id=run_id,
                reserved_cost_usd=reserved,
                actual_cost_usd=actual_cost_usd,
                feature=feature,
            )
        except Exception:
            _log.warning("guarded call: settlement failed", exc_info=True)
            settled = False
        if settled is not True:
            # Keep the exact amount as the intent; the journal redelivers it.
            _guard_signal(org_id=org_id, run_id=run_id, reserved=reserved, event="usage_known", actual_cost_usd=actual_cost_usd)
        return
    if _guard_legacy(reserved) and actual_cost_usd is not None:
        _guard_legacy_reconcile(
            org_id=org_id, workspace_id=workspace_id, run_id=run_id, reserved=reserved,
            actual_cost_usd=actual_cost_usd, feature=feature,
        )


async def _guard_settle_async(
    *, org_id: str, workspace_id: str, run_id: str, reserved: Any, actual_cost_usd: float | None, feature: str
) -> None:
    if _guard_sdk_settles(reserved):
        if actual_cost_usd is None:
            await _guard_signal_async(org_id=org_id, run_id=run_id, reserved=reserved, event="outcome_unknown")
            return
        try:
            settled = await reconcile_budget_async(
                org_id=org_id,
                workspace_id=workspace_id,
                run_id=run_id,
                reserved_cost_usd=reserved,
                actual_cost_usd=actual_cost_usd,
                feature=feature,
            )
        except Exception:
            _log.warning("guarded call: settlement failed", exc_info=True)
            settled = False
        if settled is not True:
            await _guard_signal_async(
                org_id=org_id, run_id=run_id, reserved=reserved, event="usage_known", actual_cost_usd=actual_cost_usd
            )
        return
    if _guard_legacy(reserved) and actual_cost_usd is not None:
        await _guard_legacy_reconcile_async(
            org_id=org_id, workspace_id=workspace_id, run_id=run_id, reserved=reserved,
            actual_cost_usd=actual_cost_usd, feature=feature,
        )


def _guard_reserve_event(
    *,
    event_type: str,
    ids: tuple[str, str, str, str, str | None, str],
    parent_step_id: str | None,
    agent_role: str,
    surface: str,
    model: str,
    feature: str,
    allowed: bool,
    projected_cost_usd: float | None,
    reserved_cost_usd: float | None = None,
    reason: str | None = None,
    event_sink: EventSink | None,
) -> None:
    oid, wid, rid, aid, pid, step_id = ids
    extra: dict[str, Any] = {}
    if reserved_cost_usd is not None:
        extra["reserved_cost_usd"] = reserved_cost_usd
    if reason is not None:
        extra["reason"] = reason
    _emit_event(
        _budget_event(
            event_type=event_type,
            org_id=oid,
            workspace_id=wid,
            run_id=rid,
            agent_id=aid,
            agent_role=agent_role,
            surface=surface,
            project_id=pid or "default",
            step_id=step_id,
            parent_step_id=parent_step_id,
            model=model,
            feature=feature,
            allowed=allowed,
            projected_cost_usd=projected_cost_usd,
            **extra,
        ),
        event_sink=event_sink,
    )


def _guard_model_event(
    *,
    ids: tuple[str, str, str, str, str | None, str],
    parent_step_id: str | None,
    agent_role: str,
    surface: str,
    model: str,
    feature: str,
    tokens_used: int | None,
    cost_usd: float | None,
    elapsed_ms: float,
    event_sink: EventSink | None,
) -> None:
    oid, wid, rid, aid, pid, step_id = ids
    _emit_event(
        KazenEvent(
            schema_version="1.2",
            ts_ms=now_ms(),
            event_id=new_id(),
            org_id=oid,
            workspace_id=wid,
            project_id=pid or "default",
            surface=surface,
            agent_id=aid,
            agent_role=agent_role,
            run_id=rid,
            step_id=step_id,
            parent_step_id=parent_step_id,
            event_type="model.call",
            tokens_used=tokens_used,
            # None when usage was missing or unpriceable: unknown, never a free call.
            cost_usd=None if cost_usd is None else float(cost_usd),
            latency_ms=int(elapsed_ms),
            payload={"model": model, "feature": feature, "elapsed_ms": elapsed_ms},
        ),
        event_sink=event_sink,
    )


def _guarded_call(
    fn: Callable[[], _T],
    *,
    price: Callable[[Any], tuple[int | None, float | None]],
    model: str,
    org_id: str,
    workspace_id: str,
    run_id: str,
    agent_id: str,
    agent_role: str,
    surface: str,
    project_id: str | None,
    feature: str,
    projected_cost_usd: float | None,
    input_tokens: int,
    event_sink: EventSink | None,
    increment_step: bool,
) -> _T:
    ids = _resolve_context(
        org_id=org_id,
        workspace_id=workspace_id,
        run_id=run_id,
        agent_id=agent_id,
        project_id=project_id,
    )
    oid, wid, rid, _aid, _pid, _step = ids
    parent_step_id = get_current_context().parent_step_id if get_current_context() else None
    common = dict(
        ids=ids,
        parent_step_id=parent_step_id,
        agent_role=agent_role,
        surface=surface,
        model=model,
        feature=feature,
        event_sink=event_sink,
    )

    try:
        reserved = reserve_budget(
            org_id=oid,
            workspace_id=wid,
            run_id=rid,
            model=model,
            input_tokens=input_tokens,
            estimated_cost_usd=projected_cost_usd,
            increment_step=increment_step,
            feature=feature,
        )
    except (BudgetExceeded, BudgetUnavailable) as exc:
        _guard_reserve_event(
            event_type="finops.budget.denied", allowed=False, reason=str(exc),
            projected_cost_usd=projected_cost_usd, **common,
        )
        raise
    _guard_reserve_event(
        event_type="finops.budget.reserve", allowed=True, reserved_cost_usd=float(reserved),
        projected_cost_usd=projected_cost_usd, **common,
    )

    _guard_start(org_id=oid, run_id=rid, reserved=reserved)
    started = time.perf_counter()
    try:
        resp = fn()
    except BaseException as exc:
        _guard_failed(exc=exc, org_id=oid, workspace_id=wid, run_id=rid, reserved=reserved, feature=feature)
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        tokens_used, actual_cost = price(resp)
    except BaseException:
        # Billed but not priceable (for example an unknown model under the block policy).
        _guard_signal(org_id=oid, run_id=rid, reserved=reserved, event="outcome_unknown")
        raise
    _guard_settle(org_id=oid, workspace_id=wid, run_id=rid, reserved=reserved, actual_cost_usd=actual_cost, feature=feature)
    _guard_model_event(tokens_used=tokens_used, cost_usd=actual_cost, elapsed_ms=elapsed_ms, **common)
    return resp


def _is_async_callable(fn: Any) -> bool:
    """Coroutine functions, partials of them, and objects with an async ``__call__``."""
    if inspect.iscoroutinefunction(fn):
        return True
    call = getattr(fn, "__call__", None)
    return call is not None and inspect.iscoroutinefunction(call)


def guarded_llm_call(
    fn: Callable[[], _T],
    *,
    model: str,
    org_id: str,
    workspace_id: str = "default",
    run_id: str,
    agent_id: str = "agent",
    agent_role: str = "agent",
    surface: str = "kazenai-core",
    project_id: str | None = None,
    feature: str = "",
    projected_cost_usd: float | None = None,
    input_tokens: int = 1000,
    event_sink: EventSink | None = None,
    increment_step: bool = True,
) -> _T:
    """Reserve budget, invoke provider, settle the actual cost once, emit typed events."""
    return _guarded_call(
        fn,
        price=lambda resp: _guard_llm_price(model, resp),
        model=model,
        org_id=org_id,
        workspace_id=workspace_id,
        run_id=run_id,
        agent_id=agent_id,
        agent_role=agent_role,
        surface=surface,
        project_id=project_id,
        feature=feature,
        projected_cost_usd=projected_cost_usd,
        input_tokens=input_tokens,
        event_sink=event_sink,
        increment_step=increment_step,
    )


async def aguarded_llm_call(
    fn: Callable[[], Any],
    *,
    model: str,
    org_id: str,
    workspace_id: str = "default",
    run_id: str,
    agent_id: str = "agent",
    agent_role: str = "agent",
    surface: str = "kazenai-core",
    project_id: str | None = None,
    feature: str = "",
    projected_cost_usd: float | None = None,
    input_tokens: int = 1000,
    event_sink: EventSink | None = None,
    increment_step: bool = True,
) -> Any:
    """Async wrapper: awaits async ``fn`` (or whatever ``fn`` returns, if awaitable)
    and runs a sync ``fn`` in a thread. The provider call is settled only after
    its result is complete."""
    ids = _resolve_context(
        org_id=org_id,
        workspace_id=workspace_id,
        run_id=run_id,
        agent_id=agent_id,
        project_id=project_id,
    )
    oid, wid, rid, _aid, _pid, _step = ids
    parent_step_id = get_current_context().parent_step_id if get_current_context() else None
    common = dict(
        ids=ids,
        parent_step_id=parent_step_id,
        agent_role=agent_role,
        surface=surface,
        model=model,
        feature=feature,
        event_sink=event_sink,
    )

    try:
        reserved = await reserve_budget_async(
            org_id=oid,
            workspace_id=wid,
            run_id=rid,
            model=model,
            input_tokens=input_tokens,
            estimated_cost_usd=projected_cost_usd,
            increment_step=increment_step,
            feature=feature,
        )
    except (BudgetExceeded, BudgetUnavailable) as exc:
        _guard_reserve_event(
            event_type="finops.budget.denied", allowed=False, reason=str(exc),
            projected_cost_usd=projected_cost_usd, **common,
        )
        raise
    _guard_reserve_event(
        event_type="finops.budget.reserve", allowed=True, reserved_cost_usd=float(reserved),
        projected_cost_usd=projected_cost_usd, **common,
    )

    await _guard_start_async(org_id=oid, run_id=rid, reserved=reserved)
    started = time.perf_counter()
    try:
        if _is_async_callable(fn):
            resp = await fn()
        else:
            resp = await asyncio.to_thread(fn)
        # ``lambda: async_client.create(...)`` returns an un-awaited coroutine.
        while inspect.isawaitable(resp):
            resp = await resp
    except BaseException as exc:
        await _guard_failed_async(exc=exc, org_id=oid, workspace_id=wid, run_id=rid, reserved=reserved, feature=feature)
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        tokens_used, actual_cost = _guard_llm_price(model, resp)
    except BaseException:
        await _guard_signal_async(org_id=oid, run_id=rid, reserved=reserved, event="outcome_unknown")
        raise
    await _guard_settle_async(
        org_id=oid, workspace_id=wid, run_id=rid, reserved=reserved, actual_cost_usd=actual_cost, feature=feature
    )
    _guard_model_event(tokens_used=tokens_used, cost_usd=actual_cost, elapsed_ms=elapsed_ms, **common)
    return resp


def guarded_embedding_call(
    fn: Callable[[], Any],
    *,
    model: str,
    texts: list[str],
    org_id: str,
    workspace_id: str = "default",
    run_id: str,
    agent_id: str = "agent",
    agent_role: str = "agent",
    surface: str = "kazenai-core",
    project_id: str | None = None,
    feature: str = "embedding",
    event_sink: EventSink | None = None,
) -> Any:
    """Like ``guarded_llm_call`` but priced with embedding rates, in one settlement."""
    est_tokens = sum(max(1, len(t) // 4) for t in texts)
    return _guarded_call(
        fn,
        price=lambda resp: (_usage_total_tokens(resp), _embedding_cost(model, resp, texts)),
        model=model,
        org_id=org_id,
        workspace_id=workspace_id,
        run_id=run_id,
        agent_id=agent_id,
        agent_role=agent_role,
        surface=surface,
        project_id=project_id,
        feature=feature,
        projected_cost_usd=None,
        input_tokens=est_tokens,
        event_sink=event_sink,
        increment_step=True,
    )
