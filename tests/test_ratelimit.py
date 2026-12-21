from backend.ratelimit import RateLimiter


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_blocks_after_limit_then_recovers():
    clock = Clock()
    rl = RateLimiter(3, window_sec=60, clock=clock)
    assert [rl.allow("a") for _ in range(4)] == [True, True, True, False]
    clock.t = 59
    assert rl.allow("a") is False
    clock.t = 60.5    # the first hits have left the window
    assert rl.allow("a") is True


def test_clients_are_counted_separately():
    rl = RateLimiter(1, clock=Clock())
    assert rl.allow("a") and rl.allow("b")
    assert not rl.allow("a")


def test_zero_turns_it_off():
    rl = RateLimiter(0, clock=Clock())
    assert all(rl.allow("a") for _ in range(100))


def test_blocked_requests_do_not_extend_the_block():
    clock = Clock()
    rl = RateLimiter(1, window_sec=10, clock=clock)
    assert rl.allow("a")
    clock.t = 5
    assert not rl.allow("a")   # rejected, must not be recorded
    clock.t = 10.1
    assert rl.allow("a")
