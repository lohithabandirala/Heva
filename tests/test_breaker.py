"""Circuit breaker state machine, driven with a fake clock and a fake RNG."""
from app.breaker import CircuitBreaker, State
from app.config import BreakerConfig


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(rng=lambda: 0.0, **kw):
    cfg = BreakerConfig(failure_threshold=3, latency_threshold_ms=500, cooldown_seconds=10,
                        half_open_probe_ratio=0.5, half_open_max_probes=2, half_open_success_threshold=2)
    for k, v in kw.items():
        setattr(cfg, k, v)
    clock = Clock()
    return CircuitBreaker(cfg, clock=clock, rng=rng), clock


def fail(cb, n=1):
    for _ in range(n):
        cb.record_call(False, 10, cb.generation)


def test_trips_after_n_consecutive_failures_only():
    cb, _ = make()
    fail(cb, 2)
    cb.record_call(True, 10, cb.generation)          # success resets the streak
    fail(cb, 2)
    assert cb.state == State.CLOSED
    fail(cb, 1)
    assert cb.state == State.OPEN and cb.trip_count == 1


def test_slow_success_counts_as_failure():
    cb, _ = make()
    for _ in range(3):
        cb.record_call(True, 900, cb.generation)      # over the 500 ms threshold
    assert cb.state == State.OPEN


def test_open_rejects_immediately_until_cooldown():
    cb, clock = make()
    fail(cb, 3)
    assert not cb.admit().allowed
    clock.t = 9.9
    assert not cb.admit().allowed
    assert cb.retry_after_s() > 0


def test_half_open_admits_only_a_fraction_and_caps_probes():
    rolls = iter([0.9, 0.1, 0.1, 0.1])               # 0.9 > ratio 0.5 -> not a probe
    cb, clock = make(rng=lambda: next(rolls))
    fail(cb, 3)
    clock.t = 10
    a = cb.admit()
    assert cb.state == State.HALF_OPEN and not a.allowed
    p1, p2, p3 = cb.admit(), cb.admit(), cb.admit()
    assert p1.allowed and p1.is_probe and p2.allowed
    assert not p3.allowed                              # max 2 probes in flight
    cb.probe_finished(p1)
    assert cb.probes_in_flight == 1


def test_half_open_closes_after_k_successes():
    cb, clock = make()
    fail(cb, 3)
    clock.t = 10
    cb.admit()
    g = cb.generation
    cb.record_call(True, 10, g)
    assert cb.state == State.HALF_OPEN
    cb.record_call(True, 10, g)
    assert cb.state == State.CLOSED and cb.consecutive_failures == 0
    assert cb.probes_in_flight == 0                    # probe slots never leak into CLOSED


def test_half_open_failure_reopens_and_restarts_cooldown():
    cb, clock = make()
    fail(cb, 3)
    clock.t = 10
    cb.admit()
    cb.record_call(False, 10, cb.generation)
    assert cb.state == State.OPEN and cb.trip_count == 2
    clock.t = 15
    assert not cb.admit().allowed                      # cooldown restarted at t=10
    clock.t = 20
    cb.admit()
    assert cb.state == State.HALF_OPEN


def test_stale_results_from_earlier_state_are_ignored():
    cb, clock = make()
    old_gen = cb.generation                            # batch dispatched while CLOSED
    fail(cb, 3)
    clock.t = 10
    cb.admit()                                         # now HALF_OPEN
    cb.record_call(False, 10, old_gen)                 # the slow old batch finally fails
    assert cb.state == State.HALF_OPEN                 # ...and must not re-open the circuit
