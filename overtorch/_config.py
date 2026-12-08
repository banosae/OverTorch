from dataclasses import dataclass, fields
from collections import defaultdict

MiB = 1 << 20
GiB = 1 << 30
SIZE_MAX = (1 << 63) - 1
MODE_ENV = "OVERTORCH_MODE"
CONFIG_ENV = "OVERTORCH_CONFIG"


@dataclass(frozen=True)
class Config:
    offload_threshold_bytes: int = 96 * MiB
    pinned_host_budget_bytes: int = 64 * GiB
    warmup_retention_budget_bytes: int = 28 * GiB
    shared_gpu_budget_bytes: int = 36 * GiB
    prefetch_window: int = 2
    prefetch_cache_max_entries: int = 420

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or not 0 <= value <= SIZE_MAX:
                raise ValueError(f"{field.name} must be a nonnegative integer in range")


def select_config(samples, gpu_headroom, host_allowance):
    """Choose byte-bounded settings from the first training iteration."""
    by_size = defaultdict(int)
    for logical, storage in samples:
        by_size[logical] += storage

    threshold = 0
    small_bytes = 0
    for size, storage in sorted(by_size.items()):
        if small_bytes + storage > gpu_headroom // 4:
            break
        small_bytes += storage
        threshold = size + 1

    managed = [(logical, storage) for logical, storage in samples if logical >= threshold]
    cache = min(gpu_headroom - small_bytes, sum(storage for _, storage in managed))
    host = min(host_allowance, sum(logical for logical, _ in managed))
    window = min(2, max(0, len(managed) - 1)) if cache and host else 0
    smallest = min((logical for logical, _ in managed), default=1)
    entries = min(420, len(managed), cache // smallest) if window else 0
    return Config(threshold, host, cache * 3 // 4, cache, window, entries)
