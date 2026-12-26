"""Time ReplayBuffer.update_priorities on the same workload before and after a change.

Run with PYTHONPATH pointing at the src directory of each revision.
"""

import gc
import statistics
from time import perf_counter

from litdata.pipeline import ReplayBuffer


def measure(capacity: int, size: int, stride: int) -> float:
    """Return median milliseconds per refresh, excluding setup and warm-up."""
    buffer = ReplayBuffer(capacity=capacity, prioritized=True)
    buffer.extend(range(size), priorities=[float(1 + i % 7) for i in range(size)])

    def refresh(item: int, priority: float) -> float | None:
        return priority + 1.0 if item % stride == 0 else None

    buffer.update_priorities(refresh)
    timings = []
    for _ in range(7):
        gc.collect()
        start = perf_counter()
        updated = buffer.update_priorities(refresh)
        timings.append(perf_counter() - start)
        assert updated == (size + stride - 1) // stride
    return statistics.median(timings) * 1000


if __name__ == "__main__":
    print("capacity,items,stride,median_ms")
    for capacity in (16_384, 65_536, 262_144):
        for size, stride in ((capacity, 100), (capacity, 2), (capacity, 1), (capacity // 2, 1)):
            print(f"{capacity},{size},{stride},{measure(capacity, size, stride):.3f}", flush=True)
