"""Retry an interrupted read inside one logical tool call, before duplicate detection records it."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic, sleep

from openai import APIConnectionError, APIStatusError, AuthenticationError

from . import rate_limits
from .failures import ToolFailure, ToolUnavailable

MAX_ATTEMPTS = 3  # Initial read and at most two retries, including when errors alternate.
MAX_WAIT = 75  # Total retry sleep per lookup. A longer Retry-After stops this attempt.


# An immutable value keeps parallel queries independent when their contexts are copied.
_retry_state: ContextVar[tuple[int, float] | None] = ContextVar("retry_state", default=None)


@contextmanager
def _retry_scope():
    """A nested reader and its transport share the same two extra attempts."""
    if _retry_state.get() is not None:
        yield
        return
    token = _retry_state.set((1, MAX_WAIT))
    try:
        yield
    finally:
        _retry_state.reset(token)


def current_attempt() -> int:
    state = _retry_state.get()
    return state[0] if state else 1


def reserve_retry(delay: float = 0) -> bool:
    """Reserve a retry, including retries for truncated model output inside a lookup."""
    state = _retry_state.get()
    if state is None:
        return True  # A standalone model request enforces its own retry limit.
    attempt, remaining = state
    if attempt >= MAX_ATTEMPTS or delay > remaining:
        return False
    _retry_state.set((attempt + 1, remaining - delay))
    return True


def model_quota_code(error) -> str | None:
    """Map confirmed spending limits to fixed outage codes without provider diagnostics."""
    code = getattr(error, "code", None)
    if code in ("api_key_spend_limit_exceeded", "key_spend_limit"):
        return "key_spend_limit"
    if code in ("insufficient_quota", "billing_hard_limit_reached"):
        return "insufficient_quota"
    return None


def retrieve(tool, operation, *, models=None, trace=False):
    """Keep transient failures out of evidence and preserve a separate outage status.

    Only idempotent reads belong here. The underlying providers may already have
    tried alternatives. Do not retry a refusal, an empty result or a deleted URL.
    """
    deadline = getattr(models, "deadline", None)
    if isinstance(deadline, (float, int)):
        deadline -= models.reserve_seconds
    else:
        deadline = None
    with rate_limits.within(deadline), _retry_scope():
        while True:
            try:
                return operation()
            except ToolFailure as exc:
                # HTTP authorization on a provider is a configuration problem.
                # A private page at an otherwise working site is a source limitation.
                if exc.code in ("search_auth", "service_denied", "reader_interrupted"):
                    raise ToolUnavailable(tool, exc.code, current_attempt()) from None
                if not exc.retryable and exc.code != "rate_limited":
                    raise
                code, after = exc.code, exc.retry_after
            except AuthenticationError:
                raise  # Keep credential problems visible to the caller.
            except APIStatusError as exc:
                if quota := model_quota_code(exc):
                    raise ToolUnavailable(tool, quota, current_attempt()) from None
                if exc.status_code == 403:
                    raise ToolUnavailable(tool, "service_denied", current_attempt()) from None
                if exc.status_code not in (408, 429) and exc.status_code < 500:
                    raise
                code = "rate_limited" if exc.status_code == 429 else "model_error"
                after = rate_limits.api_cooldown(exc.response.headers)
            except APIConnectionError:
                code, after = "network_error", None

            attempt = current_attempt()
            delay = max(after or 0, (5 if code == "rate_limited" else 1) * 2 ** (attempt - 1))
            if (deadline is not None and monotonic() + delay >= deadline
                    or models is not None and not models.available() or not reserve_retry(delay)):
                raise ToolUnavailable(tool, code, attempt)
            if models is not None:
                models.tool_retries.append(dict(tool=tool, code=code, attempt=attempt, wait_seconds=delay))
            if trace:
                print(f"Retry → {tool} · {code} · waiting {delay:g}s · attempt {attempt+1}/{MAX_ATTEMPTS}",
                      flush=True)
            sleep(delay)
            if deadline is not None and monotonic() >= deadline:
                raise ToolUnavailable(tool, code, attempt)
