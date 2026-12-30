"""Finalize-once reservation/settlement lifecycle for one provider stream attempt."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Mapping, Optional

from ..provider_errors import DispatchRecord, unreported_attempts


class StreamOutcome(str, Enum):
    COMPLETE = "COMPLETE"
    CUTOFF = "CUTOFF"
    CLIENT_CANCELLED = "CLIENT_CANCELLED"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    # The provider refused the request outright (HTTP 4xx such as 400/401/403/
    # 404/422/429) before doing billable work: settle exactly $0, not pending.
    REJECTED = "REJECTED"
    TRANSPORT_ERROR = "TRANSPORT_ERROR"
    UNKNOWN = "UNKNOWN"


@dataclass
class StreamUsage:
    """Provider-reported usage snapshot (authoritative when present)."""

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    raw: Any = None
    authoritative: bool = False

    def merged(self, newer: "StreamUsage") -> "StreamUsage":
        """Merge cumulative/partial provider snapshots without losing fields.

        Anthropic sends input usage in ``message_start`` and cumulative output
        usage later.  OpenAI normally sends one final complete snapshot.  For
        either provider the newest non-null field wins.
        """

        def _pick(new_value: Optional[int], old_value: Optional[int]) -> Optional[int]:
            return new_value if new_value is not None else old_value

        prompt = _pick(newer.prompt_tokens, self.prompt_tokens)
        completion = _pick(newer.completion_tokens, self.completion_tokens)
        input_tokens = _pick(newer.input_tokens, self.input_tokens)
        output_tokens = _pick(newer.output_tokens, self.output_tokens)
        effective_input = prompt if prompt is not None else input_tokens
        effective_output = completion if completion is not None else output_tokens
        # Partial providers may first report input + an initial output count,
        # then update output alone. Recompute the aggregate whenever both
        # components are known so a stale earlier total cannot survive.
        total: Optional[int]
        if effective_input is not None and effective_output is not None:
            total = int(effective_input) + int(effective_output)
        else:
            total = _pick(newer.total_tokens, self.total_tokens)

        raw: Any
        if isinstance(self.raw, dict) or isinstance(newer.raw, dict):
            raw = {}
            if isinstance(self.raw, dict):
                raw.update(self.raw)
            if isinstance(newer.raw, dict):
                raw.update(newer.raw)
        else:
            raw = newer.raw if newer.raw is not None else self.raw

        # Having both counters does not by itself prove the snapshot is final.
        # Anthropic's ``message_start`` can contain input tokens plus an initial
        # output count; only a terminal provider snapshot (for example
        # ``message_delta`` or a final Message) makes that usage authoritative.
        complete_counts = bool(
            total is not None
            or (effective_input is not None and effective_output is not None)
        )
        authoritative = bool(
            complete_counts and (self.authoritative or newer.authoritative)
        )
        return StreamUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
            raw=raw,
            authoritative=authoritative,
        )

    def as_openai_style(self) -> Optional[Dict[str, int]]:
        if not self.authoritative and self.total_tokens is None and self.prompt_tokens is None:
            return None
        prompt = self.prompt_tokens if self.prompt_tokens is not None else self.input_tokens
        completion = self.completion_tokens if self.completion_tokens is not None else self.output_tokens
        total = self.total_tokens
        if total is None and prompt is not None and completion is not None:
            total = int(prompt) + int(completion)
        out: Dict[str, int] = {}
        if prompt is not None:
            out["prompt_tokens"] = int(prompt)
            out["input_tokens"] = int(prompt)
        if completion is not None:
            out["completion_tokens"] = int(completion)
            out["output_tokens"] = int(completion)
        if total is not None:
            out["total_tokens"] = int(total)
        return out or None


@dataclass
class StreamAttempt:
    """Owns one stream attempt: hold + reservation until a single terminal finalize."""

    surface: str
    step_ctx: Any
    enforcement: Any
    held_projection: float
    reserved_cost_usd: Any
    model: str
    method: str
    # Observable-output rate: estimates in-flight spend for the stream cutoff.
    # Never a settlement price; usage at stream end is priced input/output split.
    usd_per_1k_tokens: float
    capture_mode: Any
    agent_role: str
    event_sink: Any = None
    finops: Any = None
    endpoint_url: Optional[str] = None
    endpoint_headers: Optional[Mapping[str, str]] = None
    stream_cutoff_usd: Optional[float] = None
    # The caller's explicit flat rate (monitor(..., usd_per_1k_tokens=)), if any.
    # The only flat rate settlement may apply; otherwise the pricing table prices
    # input and output tokens separately.
    settle_usd_per_1k_tokens: Optional[float] = None
    pricing_version: str = "kazenai.cost_engine.v1"
    # Captured at stream start so finalize can emit attribution after ContextVar exit.
    attribution: Optional[Mapping[str, Any]] = None
    reconcile_fn: Optional[Callable[..., Any]] = None
    pending_fn: Optional[Callable[..., Any]] = None
    reconcile_async_fn: Optional[Callable[..., Any]] = None
    pending_async_fn: Optional[Callable[..., Any]] = None
    postcall_cost_fn: Optional[Callable[..., Optional[float]]] = None
    reservation_payload_fn: Optional[Callable[[Any], dict]] = None
    emit_event_fn: Optional[Callable[..., None]] = None
    started_perf: float = field(default_factory=time.perf_counter)
    first_byte_perf: Optional[float] = None
    observed_usage: StreamUsage = field(default_factory=StreamUsage)
    estimated_output_tokens: int = 0
    estimated_spend_usd: float = 0.0
    upstream_close_attempted: bool = False
    upstream_close_ok: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _finalized: bool = False
    terminal_outcome: Optional[StreamOutcome] = None
    financial_pending: bool = False
    cost_confidence: str = "unknown"
    # Model-attempt span that outlives stream object return.
    _otel_span: Any = field(default=None, repr=False)
    _otel_token: Any = field(default=None, repr=False)
    pricing_call: Any = None
    # The requests this stream sent, retries included; None when they can't be watched.
    dispatch_record: Optional[DispatchRecord] = None

    def __post_init__(self) -> None:
        if self.pricing_call is None:
            try:
                from ..pricing_context import current_pricing

                self.pricing_call = current_pricing()
            except Exception:
                self.pricing_call = None

    def _tier_hold_usd(self) -> Optional[float]:
        pricing = self.pricing_call
        if pricing is None or not getattr(pricing, "hold_for_reconciliation", False):
            return None
        held = getattr(pricing, "held_exposure_usd", None)
        if held is None:
            held = getattr(pricing, "reserved_usd", 0) or 0
        return float(held)

    def begin_otel_span(
        self,
        *,
        provider: str | None = None,
        operation_id: str | None = None,
        attempt_id: str | None = None,
        workflow_id: str | None = None,
        feature_id: str | None = None,
        business_subject_ref: str | None = None,
        reservation_id: str | None = None,
        decision_id: str | None = None,
    ) -> None:
        """Start ``kazenai.model_attempt`` for the full stream lifetime."""
        if self._otel_span is not None:
            return
        try:
            from ..otel import build_control_attributes, start_control_span

            attrs = build_control_attributes(
                model=self.model or None,
                provider=provider,
                operation_id=operation_id
                or (self.attribution or {}).get("operation_id"),
                attempt_id=attempt_id or (self.attribution or {}).get("attempt_id"),
                workflow_id=workflow_id or (self.attribution or {}).get("workflow_id"),
                feature_id=feature_id or (self.attribution or {}).get("feature_id"),
                business_subject_ref=business_subject_ref
                or (self.attribution or {}).get("business_subject_ref"),
                reservation_id=reservation_id,
                decision_id=decision_id,
                economic_state="streaming",
            )
            span, token = start_control_span(
                "kazenai.model_attempt", kind="client", attributes=attrs
            )
            self._otel_span = span
            self._otel_token = token
        except Exception:
            self._otel_span = None
            self._otel_token = None

    def end_otel_span(self, *, error: Optional[BaseException] = None) -> None:
        if self._otel_span is None and self._otel_token is None:
            return
        try:
            from ..otel import end_control_span

            end_control_span(self._otel_span, self._otel_token, error=error)
        except Exception:
            pass
        self._otel_span = None
        self._otel_token = None

    def note_first_byte(self) -> None:
        if self.first_byte_perf is None:
            self.first_byte_perf = time.perf_counter()

    def observe_usage(self, usage: StreamUsage) -> None:
        if (
            usage.authoritative
            or usage.total_tokens is not None
            or usage.prompt_tokens is not None
            or usage.completion_tokens is not None
            or usage.input_tokens is not None
            or usage.output_tokens is not None
            or usage.raw is not None
        ):
            self.observed_usage = self.observed_usage.merged(usage)

    def observe_text_estimate(self, text: str) -> None:
        """Local observation only — never mutates shared FinOps spend."""
        if not text:
            return
        tokens = max(1, len(text) // 4)
        self.estimated_output_tokens += tokens
        if self.usd_per_1k_tokens:
            self.estimated_spend_usd += (tokens * float(self.usd_per_1k_tokens)) / 1000.0

    def should_cutoff(self) -> bool:
        if self.stream_cutoff_usd is None:
            return False
        return self.estimated_spend_usd >= float(self.stream_cutoff_usd)

    def mark_upstream_close(self, *, ok: bool) -> None:
        self.upstream_close_attempted = True
        self.upstream_close_ok = bool(ok)

    def _record_local(
        self, settle_cost: float, confidence: str, error: Optional[BaseException]
    ) -> None:
        """Count the stream on the local limit; requests of unknown cost count at the hold."""
        known = self.terminal_outcome != StreamOutcome.REJECTED and (
            confidence == "pending_reconciliation" or confidence.startswith("exact")
        )
        # The error says what the request cost only if the stream never opened.
        failed_to_open = self.first_byte_perf is None and self.terminal_outcome in (
            StreamOutcome.REJECTED,
            StreamOutcome.PROVIDER_ERROR,
        )
        self.enforcement.record_call(
            cost_usd=settle_cost if known else None,
            released_projection=self.held_projection,
            unknown_attempts=unreported_attempts(
                self.dispatch_record,
                cost_known=known,
                error=error if failed_to_open else None,
            ),
        )

    def finalize(
        self,
        outcome: StreamOutcome,
        *,
        usage: Optional[StreamUsage] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
            self.terminal_outcome = outcome
            if usage is not None:
                self.observe_usage(usage)

            auth = self.observed_usage.authoritative
            usage_dict = self.observed_usage.as_openai_style()
            tokens_used = None
            if usage_dict and "total_tokens" in usage_dict:
                tokens_used = int(usage_dict["total_tokens"])

            cost_usd: Optional[float] = None
            if auth and self.postcall_cost_fn is not None:
                cost_usd = self.postcall_cost_fn(
                    model=self.model,
                    usage=self.observed_usage.raw if self.observed_usage.raw is not None else usage_dict,
                    tokens_used=tokens_used,
                    usd_per_1k_tokens=self.settle_usd_per_1k_tokens or None,
                )

            pending = False
            confidence = "exact"
            settle_cost = 0.0
            authoritative_usage = False
            hold_usd = self._tier_hold_usd()
            if hold_usd is not None and outcome == StreamOutcome.COMPLETE and auth:
                # Known unexpected or unknown reported tier: outcome_unknown event
                # (pending callback, no actual), state pending_reconciliation.
                settle_cost = float(hold_usd)
                confidence = "pending_reconciliation"
                pending = True
                authoritative_usage = False
            elif outcome in (StreamOutcome.COMPLETE,) and auth and cost_usd is not None:
                settle_cost = float(cost_usd)
                confidence = "exact"
                pending = False
                authoritative_usage = True
            elif outcome == StreamOutcome.REJECTED:
                settle_cost = 0.0
                confidence = "exact"
                pending = False
            elif outcome == StreamOutcome.COMPLETE and not auth:
                # Observable deltas are useful for a local cutoff, but they omit
                # input, hidden reasoning and provider-side work.  Never use them
                # as authoritative settlement.
                settle_cost = 0.0
                confidence = "pending"
                pending = True
            else:
                # Cancel / error / cutoff / unknown: never silently exact zero settlement.
                settle_cost = 0.0
                confidence = "pending"
                pending = True

            reconcile_fn = self.reconcile_fn
            has_settlement_obligation = (
                self.reserved_cost_usd is not None and reconcile_fn is not None
            )
            financial_ack = False
            if self.reserved_cost_usd is not None and reconcile_fn is not None and not pending:
                try:
                    settled = reconcile_fn(
                        org_id=self.step_ctx.org_id,
                        workspace_id=self.step_ctx.workspace_id,
                        run_id=self.step_ctx.run_id,
                        reserved_cost_usd=self.reserved_cost_usd,
                        actual_cost_usd=settle_cost,
                    )
                except Exception:
                    settled = False
                # True is durable ack. None/False means settlement is still pending —
                # local finalize must not pretend FinOps accepted the debit.
                if settled is True:
                    financial_ack = True
                else:
                    pending = True
                    confidence = "exact_usage_pending_settlement"
            elif not has_settlement_obligation and not pending:
                # No shared ledger obligation: local exact usage is complete.
                financial_ack = True

            if self.reserved_cost_usd is not None and self.pending_fn is not None and pending:
                try:
                    self.pending_fn(
                        org_id=self.step_ctx.org_id,
                        workspace_id=self.step_ctx.workspace_id,
                        run_id=self.step_ctx.run_id,
                        reserved_cost_usd=self.reserved_cost_usd,
                    )
                except Exception:
                    pass

            # Local stream finalization (_finalized) is once-only and independent
            # of durable financial acknowledgment.
            from ..lifecycle_transitions import classify_settlement_delivery

            delivery = classify_settlement_delivery(
                local_finalized=True,
                financial_ack=financial_ack,
                authoritative_usage=authoritative_usage,
            )
            if delivery == "exact_usage_pending_settlement":
                pending = True
                confidence = "exact_usage_pending_settlement"
            elif delivery == "settled":
                pending = False
                confidence = "exact"

            self.financial_pending = pending
            self.cost_confidence = confidence

            # Exact provider usage is valid for the local counter even when the
            # shared settlement delivery remains pending.
            try:
                self._record_local(settle_cost, confidence, error)
            except Exception:
                pass

            if self.emit_event_fn is not None:
                # _emit_stream_model_call already fails open for telemetry
                # transport errors and deliberately re-raises public control
                # exceptions such as KazenCircuitBreaker.  Do not erase those
                # decisions here.
                self.emit_event_fn(self, settle_cost=settle_cost, tokens_used=tokens_used, error=error)
            self.end_otel_span(error=error)

    async def finalize_async(
        self,
        outcome: StreamOutcome,
        *,
        usage: Optional[StreamUsage] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        """Async twin of finalize — awaits native FinOps settle/pending callbacks.

        Do not set ``_finalized`` until settlement/pending delivery finishes
        (or a cancellation-safe pending mark is attempted). Cancellation mid-await
        must not strand an obligation behind a once-only flag.
        """
        import inspect

        with self._lock:
            if self._finalized:
                return
            if getattr(self, "_finalize_in_progress", False):
                return
            self._finalize_in_progress = True
            self.terminal_outcome = outcome
            if usage is not None:
                self.observe_usage(usage)

            auth = self.observed_usage.authoritative
            usage_dict = self.observed_usage.as_openai_style()
            tokens_used = None
            if usage_dict and "total_tokens" in usage_dict:
                tokens_used = int(usage_dict["total_tokens"])

            cost_usd: Optional[float] = None
            if auth and self.postcall_cost_fn is not None:
                cost_usd = self.postcall_cost_fn(
                    model=self.model,
                    usage=self.observed_usage.raw
                    if self.observed_usage.raw is not None
                    else usage_dict,
                    tokens_used=tokens_used,
                    usd_per_1k_tokens=self.settle_usd_per_1k_tokens or None,
                )

            pending = False
            confidence = "exact"
            settle_cost = 0.0
            authoritative_usage = False
            hold_usd = self._tier_hold_usd()
            if hold_usd is not None and outcome == StreamOutcome.COMPLETE and auth:
                # Known unexpected or unknown reported tier: outcome_unknown event
                # (pending callback, no actual), state pending_reconciliation.
                settle_cost = float(hold_usd)
                confidence = "pending_reconciliation"
                pending = True
                authoritative_usage = False
            elif outcome in (StreamOutcome.COMPLETE,) and auth and cost_usd is not None:
                settle_cost = float(cost_usd)
                confidence = "exact"
                pending = False
                authoritative_usage = True
            elif outcome == StreamOutcome.REJECTED:
                settle_cost = 0.0
                confidence = "exact"
                pending = False
            elif outcome == StreamOutcome.COMPLETE and not auth:
                settle_cost = 0.0
                confidence = "pending"
                pending = True
            else:
                settle_cost = 0.0
                confidence = "pending"
                pending = True

            reconcile = self.reconcile_async_fn or self.reconcile_fn
            pending_cb = self.pending_async_fn or self.pending_fn
            has_settlement_obligation = (
                self.reserved_cost_usd is not None and reconcile is not None
            )
            financial_ack = False

        async def _mark_pending_safe() -> None:
            if self.reserved_cost_usd is None or pending_cb is None:
                return
            try:
                marked = pending_cb(
                    org_id=self.step_ctx.org_id,
                    workspace_id=self.step_ctx.workspace_id,
                    run_id=self.step_ctx.run_id,
                    reserved_cost_usd=self.reserved_cost_usd,
                )
                if inspect.isawaitable(marked):
                    await marked
            except Exception:
                pass

        def _complete_local(*, pending_flag: bool, confidence_flag: str, ack: bool) -> None:
            from ..lifecycle_transitions import classify_settlement_delivery

            delivery = classify_settlement_delivery(
                local_finalized=True,
                financial_ack=ack,
                authoritative_usage=authoritative_usage,
            )
            conf = confidence_flag
            pend = pending_flag
            if delivery == "exact_usage_pending_settlement":
                pend = True
                conf = "exact_usage_pending_settlement"
            elif delivery == "settled":
                pend = False
                conf = "exact"
            self.financial_pending = pend
            self.cost_confidence = conf
            # Match sync finalize: exact provider usage stays on the local counter
            # even when remote settlement acknowledgment is still pending.
            try:
                self._record_local(settle_cost, conf, error)
            except Exception:
                pass
            if self.emit_event_fn is not None:
                try:
                    self.emit_event_fn(
                        self, settle_cost=settle_cost, tokens_used=tokens_used, error=error
                    )
                except Exception:
                    pass
            self.end_otel_span(error=error)
            with self._lock:
                self._finalized = True
                self._finalize_in_progress = False

        # Await network outside the lock.
        # Cancellation mid-settlement must still finish local bookkeeping and
        # leave financial_pending=True after a durable pending mark.
        try:
            if has_settlement_obligation and not pending and reconcile is not None:
                try:
                    settled = reconcile(
                        org_id=self.step_ctx.org_id,
                        workspace_id=self.step_ctx.workspace_id,
                        run_id=self.step_ctx.run_id,
                        reserved_cost_usd=self.reserved_cost_usd,
                        actual_cost_usd=settle_cost,
                    )
                    if inspect.isawaitable(settled):
                        settled = await settled
                except Exception:
                    settled = False
                except BaseException:
                    pending = True
                    confidence = "exact_usage_pending_settlement"
                    financial_ack = False
                    try:
                        await _mark_pending_safe()
                    except Exception:
                        pass
                    _complete_local(
                        pending_flag=True,
                        confidence_flag="exact_usage_pending_settlement",
                        ack=False,
                    )
                    raise
                if settled is True:
                    financial_ack = True
                else:
                    pending = True
                    confidence = "exact_usage_pending_settlement"
            elif not has_settlement_obligation and not pending:
                financial_ack = True

            if self.reserved_cost_usd is not None and pending_cb is not None and pending:
                await _mark_pending_safe()
            _complete_local(pending_flag=pending, confidence_flag=confidence, ack=financial_ack)
        except BaseException as exc:
            with self._lock:
                self._finalize_in_progress = False
                if not self._finalized:
                    # Pending mark / local completion failed before _complete_local.
                    self.financial_pending = True
                    self.cost_confidence = "exact_usage_pending_settlement"
            self.end_otel_span(error=exc if isinstance(exc, BaseException) else None)
            raise

    @property
    def finalized(self) -> bool:
        return self._finalized
