"""System resource and MPS monitoring helpers for safe local training."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import psutil
import torch


def check_system_health(min_free_disk_gb: float = 20.0) -> Dict[str, Any]:
    """Check RAM, disk space, MPS status, and macOS thermal pressure."""
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(Path.cwd())
    free_gb = disk.free / (1024 ** 3)
    avail_ram_gb = mem.available / (1024 ** 3)

    thermal = "unknown"
    try:
        out = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=2)
        thermal = " | ".join(line.strip() for line in out.splitlines() if line.strip())
    except Exception:
        pass

    mps_ok = torch.backends.mps.is_built() and torch.backends.mps.is_available()
    status = {
        "mps_available": mps_ok,
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "ram_available_gb": round(avail_ram_gb, 2),
        "ram_percent_used": mem.percent,
        "disk_free_gb": round(free_gb, 2),
        "thermal": thermal,
    }
    if free_gb < min_free_disk_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB < {min_free_disk_gb:.2f} GB")
    return status
