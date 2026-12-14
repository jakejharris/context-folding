"""Serialized RTX 3060 GPU lock and VRAM safety guard.

Every process touching CUDA in this study MUST acquire `.gpu.lock` via `fcntl.flock`
so concurrent workers never OOM the local 12 GiB RTX 3060 or trigger WDDM paging.
"""

from __future__ import annotations

import fcntl
import gc
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

DEFAULT_LOCK_PATH = Path(
    os.environ.get("CFOLD_GPU_LOCK_PATH", os.path.join(tempfile.gettempdir(), "cfold_gpu.lock"))
)
DEFAULT_MAX_VRAM_GIB = float(os.environ.get("CFOLD_MAX_VRAM_GIB", "10.5"))
DEFAULT_VRAM_LIMIT_BYTES = int(DEFAULT_MAX_VRAM_GIB * (1024**3))
SOFT_VRAM_WARN_BYTES = int(min(9.8, DEFAULT_MAX_VRAM_GIB * 0.93) * (1024**3))

logger = logging.getLogger("benchmarks.gpu_lock")


@dataclass
class GpuRunMetrics:
    """Telemetry recorded during a serialized GPU critical section."""

    lock_path: str
    wait_sec: float = 0.0
    wall_sec: float = 0.0
    peak_vram_bytes: int = 0
    peak_reserved_bytes: int = 0
    vram_limit_bytes: int = DEFAULT_VRAM_LIMIT_BYTES
    cuda_active: bool = False

    @property
    def peak_vram_gib(self) -> float:
        return self.peak_vram_bytes / float(1024**3)

    @property
    def peak_reserved_gib(self) -> float:
        return self.peak_reserved_bytes / float(1024**3)

    def to_dict(self) -> dict:
        return {
            "lock_path": self.lock_path,
            "wait_sec": round(self.wait_sec, 4),
            "wall_sec": round(self.wall_sec, 4),
            "peak_vram_bytes": int(self.peak_vram_bytes),
            "peak_vram_gib": round(self.peak_vram_gib, 4),
            "peak_reserved_bytes": int(self.peak_reserved_bytes),
            "peak_reserved_gib": round(self.peak_reserved_gib, 4),
            "vram_limit_bytes": int(self.vram_limit_bytes),
            "cuda_active": bool(self.cuda_active),
        }


def _get_torch():
    try:
        import torch  # type: ignore
        return torch
    except ImportError:
        return None


def cleanup_cuda() -> None:
    """Release Python garbage and empty PyTorch CUDA allocator cache."""
    gc.collect()
    torch = _get_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def get_vram_stats(device: Optional[int] = None) -> dict:
    """Return current and peak PyTorch CUDA memory stats in bytes and GiB."""
    torch = _get_torch()
    if torch is None or not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "peak_allocated_bytes": 0,
            "peak_reserved_bytes": 0,
            "peak_allocated_gib": 0.0,
            "peak_reserved_gib": 0.0,
        }
    dev = torch.cuda.current_device() if device is None else device
    alloc = int(torch.cuda.memory_allocated(dev))
    res = int(torch.cuda.memory_reserved(dev))
    peak_alloc = int(torch.cuda.max_memory_allocated(dev))
    peak_res = int(torch.cuda.max_memory_reserved(dev))
    return {
        "cuda_available": True,
        "device": int(dev),
        "allocated_bytes": alloc,
        "reserved_bytes": res,
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "peak_allocated_gib": round(peak_alloc / float(1024**3), 4),
        "peak_reserved_gib": round(peak_res / float(1024**3), 4),
    }


def _ancestor_holds_flock(lock_path: Path) -> bool:
    """Return True if an ancestor process is already running `flock` on `lock_path`.

    Prevents self-deadlock when a caller wraps Python with `/usr/bin/flock .gpu.lock python ...`
    while `GpuLock` also enforces `fcntl.flock` internally for direct Python invocations.
    """
    try:
        resolved = str(lock_path.resolve())
        basename = lock_path.name
        pid = os.getppid()
        for _ in range(6):
            if pid <= 1:
                break
            cmdline_p = Path(f"/proc/{pid}/cmdline")
            stat_p = Path(f"/proc/{pid}/stat")
            if not cmdline_p.exists():
                break
            raw_cmd = cmdline_p.read_bytes().decode("utf-8", errors="replace").split("\x00")
            argv0 = Path(raw_cmd[0]).name if raw_cmd and raw_cmd[0] else ""
            if argv0 == "flock" and any(
                (arg == resolved or arg == str(lock_path) or arg.endswith("/" + basename) or arg == basename)
                for arg in raw_cmd[1:]
            ):
                return True
            if not stat_p.exists():
                break
            stat_txt = stat_p.read_text(encoding="utf-8", errors="replace")
            rparen = stat_txt.rfind(")")
            if rparen < 0:
                break
            fields = stat_txt[rparen + 2 :].split()
            pid = int(fields[1]) if len(fields) > 1 else 0
    except Exception:
        return False
    return False


class GpuLock:
    """Exclusive `fcntl.flock` context manager with CUDA peak-VRAM tracking & guard.

    Parameters
    ----------
    lock_path:
        Path to the shared `.gpu.lock` file.
    vram_limit_bytes:
        Hard peak VRAM assertion limit on exit (default: 11.2 GiB).
    soft_warn_bytes:
        Soft warning threshold (default: 10.5 GiB).
    use_cuda:
        Whether to reset/query CUDA peak memory stats and empty cache.
    device:
        Optional CUDA device index.
    vram_reader:
        Optional injectable callable returning `(peak_allocated_bytes, peak_reserved_bytes)`
        for deterministic CPU-only unit & Rule-12 failure testing.
    label:
        Human-readable label for log lines.
    """

    def __init__(
        self,
        lock_path: str | Path = DEFAULT_LOCK_PATH,
        vram_limit_bytes: Optional[int] = None,
        max_vram_gib: float = DEFAULT_MAX_VRAM_GIB,
        soft_warn_bytes: int = SOFT_VRAM_WARN_BYTES,
        use_cuda: bool = True,
        device: Optional[int] = None,
        vram_reader: Optional[Callable[[], tuple[int, int]]] = None,
        label: str = "gpu_job",
    ) -> None:
        self.lock_path = Path(lock_path)
        self.max_vram_gib = float(max_vram_gib)
        self.vram_limit_bytes = (
            int(vram_limit_bytes) if vram_limit_bytes is not None else int(self.max_vram_gib * (1024**3))
        )
        self.soft_warn_bytes = min(int(soft_warn_bytes), self.vram_limit_bytes)
        self.use_cuda = bool(use_cuda)
        self.device = device
        self.vram_reader = vram_reader
        self.label = label

        self._fd: Optional[int] = None
        self._t_enter: float = 0.0
        self.metrics = GpuRunMetrics(
            lock_path=str(self.lock_path),
            vram_limit_bytes=self.vram_limit_bytes,
        )

    def __enter__(self) -> GpuRunMetrics:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        t_wait_start = time.perf_counter()
        if _ancestor_holds_flock(self.lock_path):
            self._fd = None
            self.metrics.wait_sec = 0.0
            logger.info(
                "[%s] Inherited active ancestor flock on %s (skipping nested flock)",
                self.label,
                self.lock_path,
            )
        else:
            self._fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o664)
            fcntl.flock(self._fd, fcntl.LOCK_EX)
            self.metrics.wait_sec = time.perf_counter() - t_wait_start

        if self.metrics.wait_sec >= 0.05:
            logger.info(
                "[%s] Acquired GPU lock %s after waiting %.3fs",
                self.label,
                self.lock_path,
                self.metrics.wait_sec,
            )
        else:
            logger.debug("[%s] Acquired GPU lock %s immediately", self.label, self.lock_path)

        torch = _get_torch()
        if self.use_cuda and torch is not None and torch.cuda.is_available():
            self.metrics.cuda_active = True
            dev = torch.cuda.current_device() if self.device is None else self.device
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        else:
            self.metrics.cuda_active = False

        self._t_enter = time.perf_counter()
        return self.metrics

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        vram_error: Optional[RuntimeError] = None
        try:
            self.metrics.wall_sec = time.perf_counter() - self._t_enter
            torch = _get_torch()
            if self.vram_reader is not None:
                peak_alloc, peak_res = self.vram_reader()
                self.metrics.peak_vram_bytes = int(peak_alloc)
                self.metrics.peak_reserved_bytes = int(peak_res)
            elif self.metrics.cuda_active and torch is not None and torch.cuda.is_available():
                dev = torch.cuda.current_device() if self.device is None else self.device
                torch.cuda.synchronize(dev)
                self.metrics.peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev))
                self.metrics.peak_reserved_bytes = int(torch.cuda.max_memory_reserved(dev))

            if self.metrics.peak_vram_bytes >= self.soft_warn_bytes:
                logger.warning(
                    "[%s] High peak VRAM: %.3f GiB (soft threshold %.2f GiB, hard limit %.2f GiB)",
                    self.label,
                    self.metrics.peak_vram_gib,
                    self.soft_warn_bytes / float(1024**3),
                    self.vram_limit_bytes / float(1024**3),
                )

            if self.metrics.peak_vram_bytes >= self.vram_limit_bytes:
                vram_error = RuntimeError(
                    f"[{self.label}] Peak VRAM {self.metrics.peak_vram_gib:.3f} GiB "
                    f"({self.metrics.peak_vram_bytes} B) exceeded hard guard "
                    f"{self.vram_limit_bytes / float(1024**3):.2f} GiB "
                    f"({self.vram_limit_bytes} B)."
                )
        finally:
            gc.collect()
            torch = _get_torch()
            if self.use_cuda and torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            if self._fd is not None:
                try:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
                finally:
                    os.close(self._fd)
                    self._fd = None

        logger.info(
            "[%s] Released GPU lock | wait=%.3fs wall=%.3fs peak_vram=%.3f GiB (reserved=%.3f GiB)",
            self.label,
            self.metrics.wait_sec,
            self.metrics.wall_sec,
            self.metrics.peak_vram_gib,
            self.metrics.peak_reserved_gib,
        )

        # Do not mask an existing exception from the body; raise VRAM guard error if body succeeded.
        if exc_type is None and vram_error is not None:
            raise vram_error
        return False
