"""Limits: requests per minute per caller (in memory), and daily caps on the server's own model key (in the store).

The per-minute limit protects the service; it is kept in memory, so it is per process and resets on restart. The
daily caps protect the model quota and cost, so they are counted in the database: a restart doesn't reset them, and
checking and counting happen in one transaction.
"""

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable


class RateLimiter:
    """At most `limit` requests per caller in any 60-second window (a sliding window)."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit
        self.clock = clock
        self._seen: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, caller: str) -> int | None:
        """None if allowed (and counted); otherwise the seconds to wait before the next request is allowed."""
        now = self.clock()
        with self._lock:
            seen = self._seen[caller]
            while seen and seen[0] <= now - 60:
                seen.popleft()
            if len(seen) >= self.limit:
                return max(1, int(seen[0] + 60 - now) + 1)
            seen.append(now)
            return None
