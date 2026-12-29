"""Pace HTTP GETs across notebook calls and isolated benchmark workers.

The shared schedule contains only a host digest and the next allowed time.
Keep this outside question-specific caches so a clean run respects earlier
requests. The tool layer owns the retry count and the overall time budget.
"""

import os
import sqlite3
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from math import ceil, inf
from time import monotonic, sleep, time
from urllib.parse import urlsplit

from ..config import RESULTS_DIR
from .failures import ToolFailure

# Local ceilings in requests/minute. Share the conservative anonymous limit
# across language editions, REST search and MediaWiki revision downloads.
# https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
PER_MINUTE = {"wikipedia.org": 10}
SCHEDULE = RESULTS_DIR / ".rate-limits.sqlite3"
_deadline = ContextVar("http_deadline", default=None)


def managed() -> bool:
    """A tool call already owns the retry budget, even without a wall-clock limit."""
    return _deadline.get() is not None


@contextmanager
def within(deadline: float | None):
    """Keep waiting inside the current investigation's monotonic deadline."""
    outer = _deadline.get() if managed() else inf
    token = _deadline.set(min(outer, deadline if deadline is not None else inf))
    try:
        yield
    finally:
        _deadline.reset(token)


def _service(url: str) -> str:
    host = (urlsplit(url).hostname or "").encode("idna").decode("ascii").rstrip(".")
    return "wikipedia.org" if host.endswith(".wikipedia.org") else host


def _reserve(service: str, cooldown: float | None = None) -> float:
    """Reserve one start or extend a cooldown atomically. Never sleep while locked."""
    rate = PER_MINUTE.get(service)
    if not rate and not cooldown and not SCHEDULE.exists():
        return 0
    key = sha256(service.encode()).digest()
    try:
        SCHEDULE.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if SCHEDULE.parent.is_symlink() or SCHEDULE.is_symlink():
            raise OSError
        os.close(os.open(SCHEDULE, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600))
        with closing(sqlite3.connect(SCHEDULE, timeout=0.25)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS schedule (service BLOB PRIMARY KEY, ready REAL)")
            now = time()
            db.execute("DELETE FROM schedule WHERE ready <= ?", (now,))
            row = db.execute("SELECT ready FROM schedule WHERE service=?", (key,)).fetchone()
            if row and (cooldown is None or row[0] >= now + cooldown):
                return row[0] - now
            # Space starts evenly, with a small margin at minute boundaries.
            delay = cooldown if cooldown is not None else (60 / rate + 0.1 if rate else 0)
            if delay:
                db.execute("INSERT OR REPLACE INTO schedule VALUES (?, ?)", (key, now + delay))
            return cooldown or 0
    except (OSError, sqlite3.Error):
        raise ToolFailure("network_error", "Shared request schedule unavailable.", retryable=True) from None


def wait(url: str, timeout: float) -> float:
    """Return remaining transport time after pacing, or defer a request that cannot fit."""
    service = _service(url)
    end = monotonic() + timeout
    if managed():
        end = min(_deadline.get(), end)
    while (left := end - monotonic()) > 0:
        delay = _reserve(service)
        if not delay:
            return left
        if delay >= left:
            raise ToolFailure("rate_limited", "Request deferred by service cooldown.",
                              retryable=True, retry_after=ceil(delay))
        sleep(delay)  # Another worker may take this slot. Recheck before sending.
    raise ToolFailure("timeout", "Page download timed out.", retryable=True)


def retry_after(value: str) -> float | None:
    """HTTP Retry-After can be seconds or an absolute HTTP date."""
    value = value.strip()
    if value.isascii() and value.isdigit():
        digits = value.lstrip("0") or "0"
        # A wait beyond the last representable calendar year is effectively indefinite.
        return int(digits) if len(digits) <= 12 else 10**12
    try:
        stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return max(0, stamp.timestamp() - time())
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def api_cooldown(headers) -> float | None:
    """Respect the provider's retry veto and prefer its millisecond delay."""
    if headers.get("x-should-retry", "").lower() == "false":
        return inf
    millis = headers.get("retry-after-ms", "").strip()
    if millis.isascii() and millis.isdigit():
        return float(millis) / 1000
    return retry_after(headers.get("Retry-After", ""))


def note(url: str, status: int, headers, *, quota_wait: int = 0) -> int | None:
    """Only trusted provider adapters can supply quota hints on successful reads."""
    if status == 200 and quota_wait:
        try:
            _reserve(_service(url), quota_wait)
        except ToolFailure:
            pass  # A scheduling failure must never replay a completed paid request.
        return None
    if status not in (408, 429) and not 500 <= status < 600:
        return None
    service = _service(url)
    delay = max(quota_wait, retry_after(headers.get("Retry-After", "")) or 0)
    if service == "wikipedia.org" and status in (429, 503):
        delay = max(5, delay)
    elif status == 429 and not delay:
        delay = 2
    return ceil(_reserve(service, delay)) if delay else None
