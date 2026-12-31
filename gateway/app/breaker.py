"""
Circuit breaker, implemented by hand (no libraries).

State machine
-------------

        N consecutive failed/slow backend calls
  CLOSED ─────────────────────────────────────────► OPEN
    ▲                                                 │
    │ K consecutive successful probe calls            │ cooldown elapsed
    │                                                 ▼   (checked lazily on the next request)
    └──────────────────────────────────────────── HALF_OPEN
                                                      │
                     any failed/slow probe call ──────┘──► OPEN (trip_count += 1, cooldown restarts)

What counts as a "call"
  The unit the breaker observes is ONE call to the model backend. With dynamic
  batching one call carries a whole batch, so a single bad batch of 32 counts
  as one failure, not 32. That stops one transient error from tripping the
  breaker on its own, while N bad calls in a row still trip it. A call counts as
  a failure if it errors, times out, or takes longer than latency_threshold_ms
  (a "slow success" is treated as a failure: an overloaded model is the thing
  we are protecting).

Half-open admission
  In HALF_OPEN only a fraction (probe_ratio) of incoming requests are let
  through, capped at max_probes in flight at once. Everything else is treated
  as if the circuit were still open (served from cache or rejected). This
  limits how much load hits a backend that may still be sick.

Generations (stale results)
  Every state change bumps `generation`. A request records the generation it
  was admitted under, and results from an older generation are ignored. Without
  this, a slow batch dispatched while CLOSED could finish after the breaker has
  moved to HALF_OPEN and be mistaken for a probe result.

The breaker is used from a single asyncio event loop, so no locks are needed:
there is no `await` between reading and writing state.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional

from .config import BreakerConfig


class State(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class Admission:
    allowed: bool
    is_probe: bool
    generation: int
    state: State


class CircuitBreaker:
    def __init__(self, cfg: BreakerConfig, clock: Callable[[], float] = time.monotonic,
                 rng: Callable[[], float] = random.random) -> None:
        self.cfg = cfg
        self._clock = clock
        self._rng = rng
        self.state = State.CLOSED
        self.generation = 0
        self.consecutive_failures = 0
        self.half_open_successes = 0
        self.probes_in_flight = 0
        self.opened_at: Optional[float] = None
        self.trip_count = 0
        self.rejected_count = 0
        self.transitions: List[dict] = []  # last few transitions, for /metrics

    # ------------------------------------------------------------------ #
    def _transition(self, new: State, reason: str) -> None:
        old = self.state
        self.state = new
        self.generation += 1
        if new == State.OPEN:
            self.opened_at = self._clock()
            self.trip_count += 1
            self.half_open_successes = 0
            self.probes_in_flight = 0
        elif new == State.HALF_OPEN:
            self.half_open_successes = 0
            self.probes_in_flight = 0
        elif new == State.CLOSED:
            self.opened_at = None
            self.consecutive_failures = 0
            self.half_open_successes = 0
            self.probes_in_flight = 0
        self.transitions.append({"from": old.value, "to": new.value, "reason": reason, "at": time.time()})
        self.transitions = self.transitions[-20:]
        if self.on_transition:
            self.on_transition(old, new, reason)

    on_transition: Optional[Callable[[State, State, str], None]] = None

    def _maybe_half_open(self) -> None:
        if self.state == State.OPEN and self.opened_at is not None:
            if self._clock() - self.opened_at >= self.cfg.cooldown_seconds:
                self._transition(State.HALF_OPEN, "cooldown elapsed")

    def current_state(self) -> State:
        self._maybe_half_open()
        return self.state

    # ------------------------------------------------------------------ #
    def admit(self) -> Admission:
        """Ask whether a request may go to the backend right now."""
        self._maybe_half_open()
        if self.state == State.CLOSED:
            return Admission(True, False, self.generation, self.state)
        if self.state == State.HALF_OPEN:
            if self.probes_in_flight < self.cfg.half_open_max_probes and self._rng() < self.cfg.half_open_probe_ratio:
                self.probes_in_flight += 1
                return Admission(True, True, self.generation, self.state)
        self.rejected_count += 1
        return Admission(False, False, self.generation, self.state)

    def probe_finished(self, admission: Admission) -> None:
        """Release a half-open probe slot (call once per admitted probe request)."""
        if admission.is_probe and admission.generation == self.generation and self.probes_in_flight > 0:
            self.probes_in_flight -= 1

    def record_call(self, success: bool, latency_ms: float, generation: int) -> None:
        """Record the outcome of ONE backend call (one batch)."""
        if generation != self.generation:
            return  # result belongs to an earlier state; ignore it
        failed = (not success) or latency_ms > self.cfg.latency_threshold_ms
        reason = "error" if not success else f"slow ({latency_ms:.0f}ms > {self.cfg.latency_threshold_ms:.0f}ms)"

        if self.state == State.CLOSED:
            if failed:
                self.consecutive_failures += 1
                if self.consecutive_failures >= self.cfg.failure_threshold:
                    self._transition(State.OPEN, f"{self.consecutive_failures} consecutive failed calls, last: {reason}")
            else:
                self.consecutive_failures = 0
        elif self.state == State.HALF_OPEN:
            if failed:
                self._transition(State.OPEN, f"probe failed: {reason}")
            else:
                self.half_open_successes += 1
                if self.half_open_successes >= self.cfg.half_open_success_threshold:
                    self._transition(State.CLOSED, f"{self.half_open_successes} successful probe calls")
        # In OPEN nothing is admitted, so nothing current-generation arrives here.

    def retry_after_s(self) -> float:
        if self.state == State.OPEN and self.opened_at is not None:
            return max(0.0, self.cfg.cooldown_seconds - (self._clock() - self.opened_at))
        return 0.0

    def snapshot(self) -> dict:
        state = self.current_state()
        return {
            "state": state.value,
            "trip_count": self.trip_count,
            "consecutive_failures": self.consecutive_failures,
            "half_open_successes": self.half_open_successes,
            "probes_in_flight": self.probes_in_flight,
            "rejected_requests": self.rejected_count,
            "retry_after_s": round(self.retry_after_s(), 2),
            "config": {
                "failure_threshold": self.cfg.failure_threshold,
                "latency_threshold_ms": self.cfg.latency_threshold_ms,
                "cooldown_seconds": self.cfg.cooldown_seconds,
                "half_open_probe_ratio": self.cfg.half_open_probe_ratio,
                "half_open_max_probes": self.cfg.half_open_max_probes,
                "half_open_success_threshold": self.cfg.half_open_success_threshold,
            },
            "recent_transitions": self.transitions[-5:],
        }
