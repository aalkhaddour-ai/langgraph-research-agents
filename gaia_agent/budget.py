"""One physical-request ledger per question, shared with every delegate."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil
from threading import Event, RLock
from time import monotonic

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BudgetExhausted(Exception):
    """The operation cannot start without using a protected resource."""


class RunCancelled(RuntimeError):
    """Caller cancellation is terminal, including in persistent mode."""


class BudgetProfile(BaseModel):
    """None means no overall ceiling. Bounds on individual operations still apply."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    max_calls: int | None = Field(default=50, ge=1)
    timeout: float | None = Field(default=300, gt=0)
    reserve_fraction: float = Field(default=.1, ge=0, lt=1)
    reserve_cap: float = Field(default=30, ge=0)
    request_timeout: float = Field(default=120, gt=0, le=120)
    minimum_request_seconds: float = Field(default=5, ge=0)
    recursion_multiplier: int = Field(default=8, ge=1)
    overhead_allowance: int = Field(default=32, ge=1)
    window_steps: int = Field(default=128, ge=8)
    reassess_at: int = Field(default=112, ge=2)
    stall_threshold: int = Field(default=2, ge=1)
    blocker_threshold: int = Field(default=4, ge=2)

    @model_validator(mode="after")
    def check_guards(self):
        if self.reassess_at > self.window_steps - 4:
            raise ValueError("Reassess at least four steps before the persistent graph safeguard.")
        if self.blocker_threshold <= self.stall_threshold:
            raise ValueError("Allow reassessment before reporting a persistent blocker.")
        return self

    @property
    def recursion_limit(self) -> int:
        if self.max_calls is None:
            return self.window_steps
        return self.max_calls * self.recursion_multiplier + self.overhead_allowance


PROFILES = {
    "low": BudgetProfile(),
    "medium": BudgetProfile(max_calls=100, timeout=600),
    "high": BudgetProfile(max_calls=150, timeout=900),
    "persistent": BudgetProfile(max_calls=None, timeout=None),
}


def required_calls(mode: str, *, fallback: bool, generated=False, readers=0, decoder=False) -> int:
    """Planning, proposal, outstanding checks and at most one final selection."""

    selection = int(mode == "final" or fallback)
    return 2 + int(mode == "review") + selection + int(generated) + int(decoder) + readers


class RunBudget:
    """Atomic admission, separate discovery allowance, stage reserves and cancellation."""

    def __init__(self, profile: BudgetProfile, *, search_limit: int | None = None,
                 cancellation: Event | None = None, clock=monotonic, final_reserve=1):
        if search_limit is not None and (type(search_limit) is not int or search_limit < 0):
            raise ValueError("External search allowance must be a nonnegative integer or None.")
        self.profile, self.search_limit = profile, search_limit
        self.max_calls = profile.max_calls
        self.clock = clock
        self.started = clock()
        self.deadline = self.started + profile.timeout if profile.timeout is not None else None
        self.reserve_seconds = min(profile.reserve_cap, profile.timeout * profile.reserve_fraction) if profile.timeout else 0
        self.request_headroom = min(profile.minimum_request_seconds, profile.request_timeout)
        self.cancellation = cancellation or Event()
        self.lock = RLock()
        self.final_reserve = final_reserve
        self._protected = ContextVar("outstanding_calls", default=final_reserve)
        self.calls_by_role = Counter()
        self.calls = self.searches = 0
        self._external_search_closed = False
        self.final_used = False

    def check_cancelled(self):
        if self.cancellation.is_set():
            raise RunCancelled("Investigation cancelled by the caller.")

    def remaining_model_calls(self) -> int | None:
        return None if self.max_calls is None else self.max_calls - self.calls

    def remaining_search_requests(self) -> int | None:
        with self.lock:
            if self._external_search_closed:
                return 0
            return None if self.search_limit is None else self.search_limit - self.searches

    def remaining_time_seconds(self, *, final=False) -> float | None:
        if self.deadline is None:
            return None
        reserve = 0 if final else self.reserve_seconds
        return max(0, self.deadline - self.clock() - reserve)

    @contextmanager
    def reserve_required_calls(self, count: int):
        """Protect later stages even during internal retries or a nested reader."""
        if count < 0:
            raise ValueError("A reserve cannot be negative.")
        token = self._protected.set(max(count, self._protected.get()))
        try:
            yield
        finally:
            self._protected.reset(token)

    def can_start_operation(self, calls=1, *, reserve=None, seconds=0, final=False, retry=False) -> bool:
        return self.operation_blocker(calls, reserve=reserve, seconds=seconds, final=final, retry=retry) is None

    def operation_blocker(self, calls=1, *, reserve=None, seconds=0, final=False, retry=False) -> str | None:
        """Explain the same admission decision used for dispatch, including protected work."""
        with self.lock:
            self.check_cancelled()
            if self.final_used and not (final and retry):
                return "finalized"
            protected = 0 if final else max(self._protected.get(), reserve or 0)
            available = self.remaining_model_calls()
            remaining = self.remaining_time_seconds(final=final)
            # A planned backoff must leave room to actually make the request.
            headroom = self.request_headroom if calls else 0
            if available is not None and available < calls + protected:
                return "model_calls"
            if remaining is not None and (remaining <= seconds or remaining < seconds + headroom):
                return "time"
            return None

    def charge_model_request(self, role: str, *, final=False, retry=False) -> float:
        """Charge immediately before a single SDK dispatch and return its timeout."""
        with self.lock:
            if not self.can_start_operation(final=final, retry=retry):
                raise BudgetExhausted("Insufficient time or model capacity for this stage.")
            remaining = self.remaining_time_seconds(final=final)
            if remaining is not None and (remaining <= 0 or remaining < self.request_headroom):
                raise BudgetExhausted("Too little time left to dispatch a model request.")
            self.calls += 1
            self.calls_by_role["final_decision" if final else role] += 1
            self.final_used = final
            return min(self.profile.request_timeout, remaining or self.profile.request_timeout)

    def charge_search_request(self):
        """A blocked or cached request does not consume any external units."""
        with self.lock:
            if self.remaining_search_requests() == 0:
                raise BudgetExhausted("External search allowance exhausted.")
            if not self.can_start_operation(calls=0):
                raise BudgetExhausted("No time left for search.")
            self.searches += 1

    def reject_search_before_dispatch(self):
        """Release one admission refused by an enclosing batch limit. Keep other sends charged."""
        with self.lock:
            if self.searches < 1:
                raise RuntimeError("Cannot release an unreserved search.")
            self.searches -= 1
            self._external_search_closed = True

    def progress(self) -> dict:
        seconds = self.remaining_time_seconds()
        return dict(calls_left=self.remaining_model_calls(), search_requests_left=self.remaining_search_requests(),
                    seconds_left=None if seconds is None else ceil(seconds), calls=self.calls, searches=self.searches)


_search_budget = ContextVar("search_budget", default=None)


@contextmanager
def search_accounting(budget: RunBudget):
    """Propagate admission into throttled transports and copied worker contexts."""
    token = _search_budget.set(budget)
    try:
        yield
    finally:
        _search_budget.reset(token)


def admit_search() -> RunBudget | None:
    """Call after validation and pacing, immediately before sending a request."""
    if (budget := _search_budget.get()) is not None:
        try:
            budget.charge_search_request()
        except BudgetExhausted as error:
            from .tools.failures import ToolFailure
            raise ToolFailure("search_allowance", str(error)) from None
        return budget
    return None
