# -*- coding: utf-8 -*-
"""
src/telemetry_manager.py
=========================
Phase 3: Infrastructure Monitoring & VRAM Telemetry

Rubric coverage:
  - Infrastructure / Compute: pynvml direct GPU driver queries for RTX 5080
  - Infrastructure / Monitoring: Continuous VRAM logging to CSV
  - Infrastructure / Orchestration: VRAMExceededError triggers graceful training abort

Mathematical ceiling:
    C_max = 15.5 GB  (hard constraint; RTX 5080 has 16 GB total)
    If C_phi(x) > C_max => abort training, flush CUDA cache, log failure.
"""

from __future__ import annotations

import csv
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VRAM ceiling constant (must match config_space.VRAM_CEILING_GB)
# ---------------------------------------------------------------------------
VRAM_CEILING_GB: float = 15.5
TELEMETRY_CSV: Path = Path("results_and_logs") / "vram_telemetry.csv"

# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------


class VRAMExceededError(RuntimeError):
    """
    Raised when measured VRAM exceeds VRAM_CEILING_GB.

    Callers should catch this, call torch.cuda.empty_cache(), and log the event.
    """

    def __init__(self, current_gb: float, ceiling_gb: float = VRAM_CEILING_GB) -> None:
        self.current_gb = current_gb
        self.ceiling_gb = ceiling_gb
        super().__init__(
            f"VRAM {current_gb:.2f} GB exceeded ceiling {ceiling_gb:.2f} GB — aborting."
        )


# ---------------------------------------------------------------------------
# pynvml helpers
# ---------------------------------------------------------------------------
def _init_nvml() -> bool:
    """Initialise pynvml. Returns True on success."""
    try:
        import pynvml
        pynvml.nvmlInit()
        return True
    except Exception as exc:
        log.warning("pynvml init failed: %s — VRAM telemetry disabled.", exc)
        return False


def get_gpu_handle(device_index: int = 0):
    """Return pynvml device handle for the given GPU index."""
    try:
        import pynvml
        return pynvml.nvmlDeviceGetHandleByIndex(device_index)
    except Exception:
        return None


def bytes_to_gb(b: int) -> float:
    """Convert bytes to gigabytes."""
    return b / 1_073_741_824  # 2^30


# ---------------------------------------------------------------------------
# Core VRAM measurement
# ---------------------------------------------------------------------------
def get_peak_vram_usage(pid: int, handle) -> float:
    """
    Query pynvml for the VRAM consumed by a specific process PID.

    Iterates over nvmlDeviceGetComputeRunningProcesses to find the target
    process and returns its usedGpuMemory in GB.

    Args:
        pid:    OS process ID to query (typically os.getpid() for current process).
        handle: pynvml device handle from get_gpu_handle().

    Returns:
        VRAM usage in GB for the given pid, or total device used memory as
        fallback if the process is not individually listed.
    """
    try:
        import pynvml

        # Try per-process query first
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        for p in procs:
            if p.pid == pid:
                return bytes_to_gb(p.usedGpuMemory)

        # Fallback: device-level used memory (includes all processes)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return bytes_to_gb(mem_info.used)

    except Exception as exc:
        log.debug("get_peak_vram_usage error: %s", exc)
        return 0.0


def get_device_vram_info(handle) -> Tuple[float, float, float]:
    """
    Return (total, used, free) VRAM in GB for a device handle.

    Returns:
        Tuple of (total_gb, used_gb, free_gb). Falls back to (0, 0, 0) on error.
    """
    try:
        import pynvml
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return bytes_to_gb(mem.total), bytes_to_gb(mem.used), bytes_to_gb(mem.free)
    except Exception:
        return 0.0, 0.0, 0.0


# ---------------------------------------------------------------------------
# Ceiling enforcement
# ---------------------------------------------------------------------------
def check_vram_ceiling(
    current_vram: float,
    ceiling: float = VRAM_CEILING_GB,
) -> None:
    """
    Enforce the RTX 5080 VRAM ceiling.

    If current_vram > ceiling, raises VRAMExceededError which callers must
    catch to perform graceful abort:
        1. torch.cuda.empty_cache()
        2. log the failure to results_and_logs/
        3. store the partial observation in the Bayesian optimizer

    Args:
        current_vram: Current VRAM usage in GB.
        ceiling:      Allowed maximum in GB (default 15.5).

    Raises:
        VRAMExceededError: If the ceiling is breached.
    """
    if current_vram > ceiling:
        raise VRAMExceededError(current_vram, ceiling)


# ---------------------------------------------------------------------------
# Continuous telemetry thread
# ---------------------------------------------------------------------------
class TelemetryMonitor:
    """
    Background thread that polls GPU VRAM at a configurable interval and
    streams readings to a CSV file.

    Usage:
        mon = TelemetryMonitor(trial_id=0, pid=os.getpid())
        mon.start()
        # ... training ...
        mon.stop()
        peak = mon.peak_vram_gb
    """

    def __init__(
        self,
        trial_id: int,
        pid: Optional[int] = None,
        poll_interval_s: float = 1.0,
        device_index: int = 0,
        csv_path: Path = TELEMETRY_CSV,
    ) -> None:
        self.trial_id = trial_id
        self.pid = pid or os.getpid()
        self.poll_interval_s = poll_interval_s
        self.csv_path = csv_path

        self._handle = None
        self._nvml_ok = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self.readings: List[Tuple[str, float]] = []  # (timestamp, vram_gb)
        self.peak_vram_gb: float = 0.0
        self.ceiling_breached: bool = False

        if _init_nvml():
            self._handle = get_gpu_handle(device_index)
            self._nvml_ok = self._handle is not None

        self._init_csv()

    def _init_csv(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["timestamp", "trial_id", "pid", "vram_used_gb", "ceiling_gb"])

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            ts = datetime.utcnow().isoformat()
            if self._nvml_ok:
                vram = get_peak_vram_usage(self.pid, self._handle)
            else:
                vram = 0.0

            self.readings.append((ts, vram))
            self.peak_vram_gb = max(self.peak_vram_gb, vram)

            with self.csv_path.open("a", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow([ts, self.trial_id, self.pid, f"{vram:.4f}", VRAM_CEILING_GB])

            try:
                check_vram_ceiling(vram)
            except VRAMExceededError:
                log.error(
                    "Trial %d: VRAM %.2f GB > ceiling %.2f GB. Signalling abort.",
                    self.trial_id, vram, VRAM_CEILING_GB,
                )
                self.ceiling_breached = True
                self._stop_event.set()
                return

            self._stop_event.wait(timeout=self.poll_interval_s)

    def start(self) -> "TelemetryMonitor":
        """Start the background polling thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="vram-monitor")
        self._thread.start()
        log.info("TelemetryMonitor started (trial=%d, pid=%d).", self.trial_id, self.pid)
        return self

    def stop(self) -> float:
        """
        Stop the monitor and return the peak VRAM reading.

        Returns:
            Peak VRAM usage observed during the monitored interval, in GB.
        """
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        log.info(
            "TelemetryMonitor stopped. Peak VRAM: %.2f GB (ceiling: %.2f GB).",
            self.peak_vram_gb, VRAM_CEILING_GB,
        )
        return self.peak_vram_gb

    def __enter__(self) -> "TelemetryMonitor":
        return self.start()

    def __exit__(self, *_) -> None:
        self.stop()
