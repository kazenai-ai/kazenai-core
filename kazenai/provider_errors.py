"""Classify provider errors for settlement: did the provider do billable work?"""

from __future__ import annotations

import socket

from .enforcement import UnsupportedModeError

# 4xx statuses that do NOT prove the provider skipped the work: a timeout
# (408), a conflict (409) and a client-closed request (499) can follow billing.
_AMBIGUOUS_4XX = frozenset({408, 409, 499})


def _is_refusal_status(code: int) -> bool:
    return 400 <= code < 500 and code not in _AMBIGUOUS_4XX


def is_definitive_provider_rejection(exc: BaseException) -> bool:
    """True when the provider refused the request before doing billable work.

    HTTP 4xx from the provider SDK (bad request, auth, permission, model not
    found, unprocessable, rate limited) means nothing was generated, so the
    reservation settles at exactly $0 instead of being held as pending.
    Timeouts, connection errors and 5xx stay pending: the provider may have
    done the work.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        return False
    try:
        code = int(status)
    except (TypeError, ValueError):
        return False
    return _is_refusal_status(code)


def is_request_never_sent(exc: BaseException) -> bool:
    """True when the error proves the request never reached the provider.

    The connection was never made (DNS failure, connection refused, connect timeout,
    no free pooled connection), or the client's own dispatch gate refused the request.
    A read timeout or a dropped connection proves nothing: the request had gone out.
    """
    never_sent: tuple[type[BaseException], ...] = (
        ConnectionRefusedError,
        socket.gaierror,
        UnsupportedModeError,
    )
    try:
        import httpx

        never_sent += (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.UnsupportedProtocol)
    except ImportError:  # pragma: no cover - the provider SDKs install httpx
        pass
    # The provider SDKs wrap the transport error (``raise APIConnectionError from err``).
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, never_sent):
            return True
        seen.add(id(current))
        current = current.__cause__
    return False


class DispatchRecord:
    """What happened to the requests one guarded call sent, provider-SDK retries included.

    The SDK reports only its last attempt, so an earlier one that timed out and may have
    been billed is visible only where requests are sent (``_dispatch_gate``).
    """

    __slots__ = ("may_have_billed",)

    def __init__(self) -> None:
        self.may_have_billed = 0

    def answered(self, status_code: int) -> None:
        if not _is_refusal_status(status_code):
            self.may_have_billed += 1

    def failed(self, exc: BaseException) -> None:
        if not (is_definitive_provider_rejection(exc) or is_request_never_sent(exc)):
            self.may_have_billed += 1


def unreported_attempts(
    record: DispatchRecord | None,
    *,
    cost_known: bool,
    error: BaseException | None = None,
) -> int:
    """How many requests behind one call may be billed without a reported cost.

    ``cost_known`` means the last request reported its cost, so only earlier ones count.
    Without a record (a client the dispatch gate can't watch) the call counts as one
    request, judged by the ``error`` that ended it.
    """
    if record is not None:
        return max(0, record.may_have_billed - int(cost_known))
    if cost_known:
        return 0
    if error is not None and (is_definitive_provider_rejection(error) or is_request_never_sent(error)):
        return 0
    return 1
