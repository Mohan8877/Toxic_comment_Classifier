"""Small per-process sliding-window limiter with optional trusted-proxy IP resolution."""
from collections import defaultdict, deque
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request, status

from src.config import PREDICTION_RATE_LIMIT, PREDICTION_RATE_WINDOW_SECONDS, TRUSTED_PROXY_HOSTS

_events: dict[str, deque[float]] = defaultdict(deque)
_lock = Lock()


def _resolve_client_ip(request: Request) -> str:
    direct_host = request.client.host if request.client else "unknown"
    if TRUSTED_PROXY_HOSTS and direct_host in TRUSTED_PROXY_HOSTS:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            for ip in reversed(parts):
                if ip not in TRUSTED_PROXY_HOSTS:
                    return ip
            if parts:
                return parts[0]
    return direct_host


def enforce_prediction_rate_limit(request: Request) -> None:
    host = _resolve_client_ip(request)
    now = monotonic()
    with _lock:
        events = _events[host]
        cutoff = now - PREDICTION_RATE_WINDOW_SECONDS
        while events and events[0] <= cutoff:
            events.popleft()
        if len(events) >= PREDICTION_RATE_LIMIT:
            retry_after = max(1, int(events[0] + PREDICTION_RATE_WINDOW_SECONDS - now))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Prediction rate limit exceeded. Try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        events.append(now)
        if len(_events) > 10000:
            for key in list(_events):
                if not _events[key] or _events[key][-1] <= cutoff:
                    _events.pop(key, None)


def clear_rate_limit_state() -> None:
    """Test helper; does not expose client identifiers."""
    with _lock:
        _events.clear()
