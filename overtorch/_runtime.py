from contextlib import contextmanager
import ctypes as C
from dataclasses import asdict, fields
from functools import lru_cache
import json
import os
from pathlib import Path

from ._config import CONFIG_ENV, MODE_ENV, Config, GiB, select_config


class _Settings(C.Structure):
    _fields_ = [(field.name, C.c_size_t) for field in fields(Config)]


class _Sample(C.Structure):
    _fields_ = [("logical_bytes", C.c_size_t), ("storage_bytes", C.c_size_t)]


class _Statistics(C.Structure):
    _fields_ = [
        (name, C.c_size_t)
        for name in (
            "retained_activation_count",
            "d2h_count",
            "pinned_d2h_count",
            "prefetch_issued",
            "prefetch_used",
            "demand_restorations",
            "peak_shared_gpu_bytes",
            "peak_prefetch_entries",
        )
    ]


@lru_cache
def _library():
    import torch

    try:
        library = C.CDLL(str(Path(torch.__file__).parent / "lib" / "libtorch_cpu.so"))
        library.overtorch_error.argtypes = []
        library.overtorch_error.restype = C.c_char_p
        library.overtorch_begin_iteration.argtypes = [
            C.c_int, C.c_int, C.c_bool, C.POINTER(_Settings)
        ]
        library.overtorch_begin_iteration.restype = C.c_int
        library.overtorch_end_iteration.argtypes = [
            C.c_bool, C.POINTER(_Statistics), C.POINTER(C.c_size_t)
        ]
        library.overtorch_end_iteration.restype = C.c_int
        library.overtorch_trim_pinned_pool.argtypes = []
        library.overtorch_trim_pinned_pool.restype = C.c_int
        library.overtorch_calibration_data.argtypes = [C.POINTER(_Sample)]
        library.overtorch_calibration_data.restype = None
    except (OSError, AttributeError) as error:
        raise RuntimeError("OverTorch requires its CUDA-enabled PyTorch build") from error
    return library


def _check(library, status):
    if status:
        raise RuntimeError(library.overtorch_error().decode())


def _host_allowance():
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        path = next(
            line.split(":", 2)[2]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        )
        cgroup = Path("/sys/fs/cgroup") / path.lstrip("/")
        for directory in (cgroup, *cgroup.parents):
            if directory == Path("/sys/fs"):
                break
            limit = (directory / "memory.max").read_text().strip()
            if limit != "max":
                used = int((directory / "memory.current").read_text())
                available = min(available, max(0, int(limit) - used))
    except (OSError, StopIteration, ValueError):
        pass

    local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("SLURM_NTASKS_PER_NODE", "1")))
    return min(64 * GiB, available // (4 * max(1, local_ranks)))


_dynamic_config = {}


@contextmanager
def iteration(epoch, device=None):
    """Wrap one complete eager training step. Epoch numbering starts at zero."""
    mode = os.environ.get(MODE_ENV)
    metrics = {}
    if mode is None:
        yield metrics
        return

    import torch

    if type(epoch) is not int or not 0 <= epoch < (1 << 31):
        raise ValueError("epoch must be a nonnegative int32")
    if device is None:
        device = torch.cuda.current_device()
    elif not isinstance(device, int):
        spec = torch.device(device)
        if spec.type != "cuda":
            raise ValueError("OverTorch requires a CUDA device")
        device = spec.index if spec.index is not None else torch.cuda.current_device()
    library = _library()

    calibration = False
    if mode == "manual":
        config = Config(**json.loads(os.environ.get(CONFIG_ENV, "{}")))
    elif mode == "dynamic":
        config = _dynamic_config.get(device)
        calibration = config is None
        if calibration:
            if epoch != 0:
                raise ValueError("dynamic mode must start in epoch 0")
            torch.cuda.synchronize(device)
            free_before, total = torch.cuda.mem_get_info(device)
            allocated_before = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            host_allowance = _host_allowance()
            config = Config(0, host_allowance, 0, 0, 0, 0)
    else:
        raise ValueError(f"unsupported OverTorch mode {mode!r}")

    settings = _Settings(*asdict(config).values())
    _check(library, library.overtorch_begin_iteration(device, epoch, calibration, C.byref(settings)))
    stats, count = _Statistics(), C.c_size_t()
    try:
        yield metrics
    except BaseException:
        library.overtorch_end_iteration(False, C.byref(stats), C.byref(count))
        raise
    _check(library, library.overtorch_end_iteration(True, C.byref(stats), C.byref(count)))
    metrics.update((name, getattr(stats, name)) for name, _ in stats._fields_)
    metrics["calibration"] = calibration

    if calibration:
        torch.cuda.synchronize(device)
        peak_delta = max(0, torch.cuda.max_memory_allocated(device) - allocated_before)
        reserve = min(GiB, total // 20)
        gpu_headroom = max(0, free_before - peak_delta - reserve)
        data = (_Sample * count.value)()
        library.overtorch_calibration_data(data)
        _check(library, library.overtorch_trim_pinned_pool())
        samples = [(row.logical_bytes, row.storage_bytes) for row in data]
        config = select_config(samples, gpu_headroom, host_allowance)
        _dynamic_config[device] = config
        print(json.dumps({
            "overtorch": "dynamic_configuration",
            "rank": int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0))),
            "device": device,
            "calibration_candidates": len(samples),
            "gpu_headroom_bytes": gpu_headroom,
            "config": asdict(config),
        }), flush=True)
