"""Small per-process sliding-window limiter for the single-instance deployment."""
from collections import defaultdict, deque
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request, status

from src.config import PREDICTION_RATE_LIMIT, PREDICTION_RATE_WINDOW_SECONDS

_events: dict[str, deque[float]] = defaultdict(deque)
_lock = Lock()


def enforce_prediction_rate_limit(request: Request) -> None:
    host = request.client.host if request.client else "unknown"
    now = monotonic()
    with _lock:
        events = _events[host]
        cutoff = now - PREDICTION_RATE_WINDOW_SECONDS
        while events and events[0] <= cutoff:
            events.popleft()
        if len(events) >= PREDICTION_RATE_LIMIT:
            retry_after = max(1, int(events[0] + PREDICTION_RATE_WINDOW_SECONDS - now))
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Prediction rate limit exceeded. Try again shortly.",
                                headers={"Retry-After": str(retry_after)})
        events.append(now)
        if len(_events) > 10000:
            for key in list(_events):
                if not _events[key] or _events[key][-1] <= cutoff:
                    _events.pop(key, None)


def clear_rate_limit_state() -> None:
    """Test helper; does not expose client identifiers."""
    with _lock:
        _events.clear()
