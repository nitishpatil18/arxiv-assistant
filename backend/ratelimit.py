"""small in-memory sliding-window rate limiter. one process only, resets on restart."""
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, limit: int, window_sec: float = 60.0, clock=time.monotonic):
        self.limit = limit
        self.window = window_sec
        self.clock = clock
        self._hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        """record a request for key and say whether it is within the limit."""
        if self.limit <= 0:
            return True   # 0 turns the limiter off
        now = self.clock()
        hits = self._hits[key]
        while hits and now - hits[0] >= self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        if len(self._hits) > 10_000:   # forget clients that have gone quiet
            for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
                del self._hits[k]
        return True
