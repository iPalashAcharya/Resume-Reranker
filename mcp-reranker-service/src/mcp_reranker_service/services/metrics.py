from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter


class MetricsRegistry:
    def __init__(self) -> None:
        self.counters: dict[str, int] = defaultdict(int)
        self.timers_ms: dict[str, list[float]] = defaultdict(list)

    def inc(self, key: str, count: int = 1) -> None:
        self.counters[key] += count

    @contextmanager
    def timed(self, key: str):
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = (perf_counter() - start) * 1000
            self.timers_ms[key].append(elapsed)


metrics = MetricsRegistry()
