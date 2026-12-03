"""Spending limits, rates and costs that aren't valid numbers must never switch a limit off.

Every comparison with NaN is false, so a NaN limit never refused a call, a NaN rate
made every cost NaN, and one NaN cost made the running total NaN and disabled the
limit for good. A negative cost made room under the limit.
"""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

from kazenai import BudgetExceeded, SharedBudget, monitor
from kazenai.enforcement import (
    Enforcement,
    StreamCutoffError,
    validate_limit_usd,
    validate_rate_usd,
    validate_soft_pause_pct,
)
from kazenai.monitor import patch_anthropic, patch_openai
from kazenai._async_provider import patch_anthropic_async, patch_openai_async

NON_FINITE = [float("nan"), float("inf"), float("-inf"), "nan", "inf"]
INVALID = NON_FINITE + [-0.01, -1, 10**400, "five", object(), True, False]


class _Log:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def error(self, msg: str, *args, **kwargs) -> None:
        self.errors.append(msg)

    def exception(self, msg: str, *args, **kwargs) -> None:
        self.errors.append(msg)


# --- validators -------------------------------------------------------------


@pytest.mark.parametrize("validate", [validate_limit_usd, validate_rate_usd])
@pytest.mark.parametrize("value", INVALID)
def test_validators_refuse_invalid_values(validate, value):
    with pytest.raises(ValueError, match="finite, non-negative number"):
        validate(value, name="x")


@pytest.mark.parametrize("validate", [validate_limit_usd, validate_rate_usd])
@pytest.mark.parametrize("value,expected", [(None, None), (0, 0.0), (1.5, 1.5), ("2", 2.0)])
def test_validators_accept_finite_non_negative_and_none(validate, value, expected):
    assert validate(value) == expected


def test_huge_value_message_is_short():
    with pytest.raises(ValueError) as info:
        validate_limit_usd(10**400)
    assert len(str(info.value)) < 150


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, None, True, "x"])
def test_soft_pause_pct_refuses_invalid(value):
    with pytest.raises(ValueError, match="soft_pause_pct must be a finite, non-negative number"):
        validate_soft_pause_pct(value)


@pytest.mark.parametrize("value", [0, 0.5, 0.9, 1, 100.0])
def test_soft_pause_pct_accepts_values_above_one(value):
    # 100 is how the examples turn the early pause off.
    assert validate_soft_pause_pct(value) == float(value)


@pytest.mark.parametrize("value", [float("nan"), -0.5, True])
def test_monitor_refuses_invalid_soft_pause_pct(value):
    with pytest.raises(ValueError, match="soft_pause_pct"):
        monitor(SimpleNamespace(), soft_pause_pct=value)


# --- limits -----------------------------------------------------------------


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -1.0, 10**400, True])
def test_shared_budget_refuses_invalid(value):
    with pytest.raises(ValueError, match="finite, non-negative"):
        SharedBudget(value)


def test_shared_budget_refuses_none():
    with pytest.raises(ValueError, match="finite, non-negative"):
        SharedBudget(None)  # type: ignore[arg-type]


def test_shared_budget_accepts_zero_and_enforces():
    budget = SharedBudget(0.0)
    with pytest.raises(BudgetExceeded):
        budget.enforcement.check_local(projected_cost_usd=0.01)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, 10**400])
def test_enforcement_refuses_invalid_limit(value):
    with pytest.raises(ValueError, match="max_cost_usd"):
        Enforcement(max_cost_usd=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_monitor_refuses_invalid_max_budget(value):
    with pytest.raises(ValueError, match="max_budget_usd"):
        monitor(SimpleNamespace(), max_budget_usd=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_monitor_refuses_invalid_stream_cutoff(value):
    with pytest.raises(ValueError, match="stream_cutoff_usd"):
        monitor(SimpleNamespace(), stream_cutoff_usd=value)


# --- rates and cutoffs on the patch functions ---------------------------------

_SYNC = dict(org_id="o", project_id="p", agent_id="a")
_ASYNC = dict(
    org_id="o", project_id="p", workspace_id="w", agent_id="a", agent_role="agent",
    debug=False, event_sink=None, finops=None, enforcement=Enforcement(),
    capture_mode=None, business_subject_ref=None, feature_id=None, workflow_id=None,
    feature=None, operation_id=None, attempt_id=None,
)
PATCHES = [
    pytest.param(patch_openai, _SYNC, id="patch_openai"),
    pytest.param(patch_anthropic, _SYNC, id="patch_anthropic"),
    pytest.param(patch_openai_async, _ASYNC, id="patch_openai_async"),
    pytest.param(patch_anthropic_async, _ASYNC, id="patch_anthropic_async"),
]


@pytest.mark.parametrize("patch,kwargs", PATCHES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.5])
def test_patch_refuses_invalid_rate(patch, kwargs, value):
    client = SimpleNamespace()
    with pytest.raises(ValueError, match="usd_per_1k_tokens"):
        patch(client, **kwargs, usd_per_1k_tokens=value)
    assert vars(client) == {}  # refused before the client was touched


@pytest.mark.parametrize("patch,kwargs", PATCHES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.5])
def test_patch_refuses_invalid_stream_cutoff(patch, kwargs, value):
    with pytest.raises(ValueError, match="stream_cutoff_usd"):
        patch(SimpleNamespace(), **kwargs, stream_cutoff_usd=value)


# --- limits from apply_server_decision --------------------------------------------


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "nan", -1.0, 10**400])
def test_server_decision_with_invalid_limit_keeps_current_limit(value):
    log = _Log()
    e = Enforcement(max_cost_usd=1.0, logger=log)
    asyncio.run(e.apply_server_decision({"max_cost_usd": value, "calls_per_minute": 7}))
    snap = e.snapshot()
    assert snap["max_cost_usd"] == 1.0
    # The rest of the decision still applies.
    assert snap["calls_per_minute"] == 7
    assert any("server_limit_rejected" in m for m in log.errors)
    with pytest.raises(BudgetExceeded):
        e.check_local(projected_cost_usd=2.0)


def test_server_decision_with_valid_limit_still_applies():
    e = Enforcement(max_cost_usd=1.0)
    asyncio.run(e.apply_server_decision({"max_cost_usd": 5.0}))
    assert e.snapshot()["max_cost_usd"] == 5.0
    asyncio.run(e.apply_server_decision({"max_cost_usd": None}))
    assert e.snapshot()["max_cost_usd"] is None


# --- projections ------------------------------------------------------------------


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.5, 10**400])
def test_invalid_projection_is_refused_when_capped(value):
    e = Enforcement(max_cost_usd=10.0)
    with pytest.raises(BudgetExceeded, match="not a finite, non-negative number"):
        e.check_local(projected_cost_usd=value)
    assert e.snapshot()["pending_projected_usd"] == 0.0


@pytest.mark.parametrize("value", [float("nan"), -0.5])
def test_invalid_projection_holds_nothing_when_uncapped(value):
    e = Enforcement()
    assert e.check_local(projected_cost_usd=value) == 0.0
    assert e.snapshot()["pending_projected_usd"] == 0.0


# --- recorded costs ---------------------------------------------------------------


def _admitted(cost, *, attempts=50, limit=1.0, hold=0.5):
    e = Enforcement(max_cost_usd=limit, logger=_Log())
    admitted = 0
    for _ in range(attempts):
        try:
            held = e.check_local(projected_cost_usd=hold)
        except BudgetExceeded:
            continue
        admitted += 1
        e.record_call(cost_usd=cost, released_projection=held)
    return admitted, e


@pytest.mark.parametrize("cost", [0.5, float("nan"), float("inf"), -100.0, "abc", 10**400])
def test_invalid_cost_is_charged_at_the_hold(cost):
    # $1 limit, $0.50 held per call: an invalid cost must count like a real $0.50
    # one. Before the fix NaN and -100 admitted all 50 calls, and on the first fix
    # infinity did too.
    admitted, e = _admitted(cost)
    assert admitted == 2
    snap = e.snapshot()
    assert snap["cumulative_cost_usd"] == pytest.approx(1.0)
    assert snap["pending_projected_usd"] == 0.0


def test_invalid_cost_is_logged():
    log = _Log()
    e = Enforcement(max_cost_usd=1.0, logger=log)
    held = e.check_local(projected_cost_usd=0.25)
    e.record_call(cost_usd=float("nan"), released_projection=held)
    assert any("invalid_cost_charged_at_hold" in m and "charged_usd=0.250000" in m for m in log.errors)


def test_negative_cost_does_not_make_room():
    e = Enforcement(max_cost_usd=1.0, logger=_Log())
    e.record_call(cost_usd=0.9)
    held = e.check_local(projected_cost_usd=0.05)
    e.record_call(cost_usd=-100.0, released_projection=held)
    assert e.remaining_budget_usd() == pytest.approx(0.05)
    with pytest.raises(BudgetExceeded):
        e.check_local(projected_cost_usd=0.1)


def test_invalid_cost_without_hold_keeps_the_total_finite():
    e = Enforcement(max_cost_usd=1.0, logger=_Log())
    e.record_call(cost_usd=0.5)
    e.record_call(cost_usd=float("nan"))
    snap = e.snapshot()
    assert not math.isnan(snap["cumulative_cost_usd"])
    assert snap["cumulative_cost_usd"] == pytest.approx(0.5)
    with pytest.raises(BudgetExceeded):
        e.check_local(projected_cost_usd=0.6)


def test_invalid_cost_with_enforce_cuts_off_at_the_hold():
    e = Enforcement(max_cost_usd=1.0, logger=_Log())
    e.record_call(cost_usd=0.9)
    with pytest.raises(StreamCutoffError) as info:
        e.record_call(cost_usd=float("nan"), enforce=True, released_projection=0.2)
    assert info.value.blocked_usd == pytest.approx(0.2)


def test_invalid_release_leaves_pending_holds_alone():
    e = Enforcement(max_cost_usd=1.0)
    held = e.check_local(projected_cost_usd=0.4)
    e.release_projection(float("nan"))
    e.record_call(cost_usd=None, released_projection=float("nan"))
    assert e.snapshot()["pending_projected_usd"] == pytest.approx(held)
