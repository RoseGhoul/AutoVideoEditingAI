"""Hardware resource management, CUDA DLL registration, and GPU/CPU device selection."""

from __future__ import annotations

import gc
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger("ave.core.resource_manager")

_DLL_HANDLES: list[object] = []


class GpuSnapshot(BaseModel):
    available: bool = False
    name: str | None = None
    total_vram_mb: int = 0
    free_vram_mb: int = 0
    driver_version: str | None = None
    resolve_running: bool = False


class ComputeSelection(BaseModel):
    requested_device: Literal["auto", "cuda", "cpu"]
    resolved_device: Literal["cuda", "cpu"]
    compute_type: str
    reason: str
    gpu: GpuSnapshot = Field(default_factory=GpuSnapshot)
    warnings: list[str] = Field(default_factory=list)


def register_nvidia_dll_directories() -> list[str]:
    """Register pip-installed `nvidia/*/bin` DLL folders on Windows so CTranslate2 finds cuBLAS/cuDNN."""
    registered: list[str] = []
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return registered

    site_candidates: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry)
        nvidia_dir = p / "nvidia"
        if nvidia_dir.is_dir():
            site_candidates.append(nvidia_dir)

    seen: set[str] = set()
    for nvidia_dir in site_candidates:
        for bin_dir in sorted(nvidia_dir.glob("*/bin")):
            resolved = str(bin_dir.resolve())
            if resolved in seen or not bin_dir.is_dir():
                continue
            seen.add(resolved)
            try:
                handle = os.add_dll_directory(resolved)
                _DLL_HANDLES.append(handle)
                if resolved not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = resolved + os.pathsep + os.environ.get("PATH", "")
                registered.append(resolved)
            except OSError as exc:
                logger.debug("Could not register DLL dir %s: %s", resolved, exc)
    return registered


def is_resolve_process_running() -> bool:
    """Detect whether DaVinci Resolve is currently open (useful for GPU VRAM contention warnings)."""
    if sys.platform != "win32":
        return False
    try:
        completed = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Resolve.exe", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return "Resolve.exe" in completed.stdout
    except Exception:
        return False


def query_nvidia_gpu() -> GpuSnapshot:
    """Query NVIDIA GPU memory status via `nvidia-smi` without importing heavy GPU frameworks."""
    resolve_running = is_resolve_process_running()
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return GpuSnapshot(available=False, resolve_running=resolve_running)

    try:
        completed = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return GpuSnapshot(available=False, resolve_running=resolve_running)
        line = completed.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            return GpuSnapshot(available=False, resolve_running=resolve_running)
        return GpuSnapshot(
            available=True,
            name=parts[0],
            total_vram_mb=int(float(parts[1])),
            free_vram_mb=int(float(parts[2])),
            driver_version=parts[3],
            resolve_running=resolve_running,
        )
    except Exception:
        return GpuSnapshot(available=False, resolve_running=resolve_running)


def ctranslate2_cuda_available() -> bool:
    """Check whether CTranslate2 detects at least one usable CUDA device."""
    register_nvidia_dll_directories()
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        return False


def select_whisper_compute(
    requested_device: Literal["auto", "cuda", "cpu"] = "auto",
    requested_compute_type: str = "auto",
    min_cuda_free_vram_mb: int = 1800,
    gpu_snapshot: GpuSnapshot | None = None,
    ct2_cuda_ready: bool | None = None,
) -> ComputeSelection:
    """Choose CUDA vs CPU and compute precision safely for the RTX 3050 6GB system."""
    gpu = gpu_snapshot if gpu_snapshot is not None else query_nvidia_gpu()
    warnings: list[str] = []

    if gpu.resolve_running:
        warnings.append(
            "DaVinci Resolve is currently open; GPU VRAM may be shared with Resolve. "
            "Close Resolve during long GPU transcription runs for maximum stability."
        )

    def _pick_compute_type(device: Literal["cuda", "cpu"]) -> str:
        if requested_compute_type and requested_compute_type != "auto":
            return requested_compute_type
        return "float16" if device == "cuda" else "int8"

    if requested_device == "cpu":
        return ComputeSelection(
            requested_device="cpu",
            resolved_device="cpu",
            compute_type=_pick_compute_type("cpu"),
            reason="CPU explicitly requested.",
            gpu=gpu,
            warnings=warnings,
        )

    cuda_ready = ct2_cuda_ready if ct2_cuda_ready is not None else ctranslate2_cuda_available()

    if requested_device == "cuda":
        if not gpu.available or not cuda_ready:
            warnings.append(
                "CUDA was requested but CTranslate2 CUDA runtime is unavailable; falling back to CPU."
            )
            return ComputeSelection(
                requested_device="cuda",
                resolved_device="cpu",
                compute_type="int8",
                reason="CUDA unavailable; automatic CPU fallback applied.",
                gpu=gpu,
                warnings=warnings,
            )
        if gpu.free_vram_mb < min_cuda_free_vram_mb:
            warnings.append(
                f"Low free VRAM ({gpu.free_vram_mb} MiB < {min_cuda_free_vram_mb} MiB threshold); "
                "using int8_float16 on CUDA to minimize OOM risk."
            )
            ct = (
                "int8_float16"
                if requested_compute_type in ("auto", "float16")
                else requested_compute_type
            )
            return ComputeSelection(
                requested_device="cuda",
                resolved_device="cuda",
                compute_type=ct,
                reason=f"CUDA requested with low VRAM ({gpu.free_vram_mb} MiB free); using {ct}.",
                gpu=gpu,
                warnings=warnings,
            )
        return ComputeSelection(
            requested_device="cuda",
            resolved_device="cuda",
            compute_type=_pick_compute_type("cuda"),
            reason=f"CUDA ready on {gpu.name} ({gpu.free_vram_mb} MiB free).",
            gpu=gpu,
            warnings=warnings,
        )

    # requested_device == "auto"
    if gpu.available and cuda_ready and gpu.free_vram_mb >= min_cuda_free_vram_mb:
        return ComputeSelection(
            requested_device="auto",
            resolved_device="cuda",
            compute_type=_pick_compute_type("cuda"),
            reason=f"Auto-selected CUDA on {gpu.name} ({gpu.free_vram_mb} MiB free).",
            gpu=gpu,
            warnings=warnings,
        )

    fallback_reason = (
        f"Free VRAM ({gpu.free_vram_mb} MiB) below {min_cuda_free_vram_mb} MiB threshold"
        if gpu.available and cuda_ready
        else "CUDA runtime not available"
    )
    warnings.append(f"Falling back to CPU int8 transcription ({fallback_reason}).")
    return ComputeSelection(
        requested_device="auto",
        resolved_device="cpu",
        compute_type=_pick_compute_type("cpu"),
        reason=f"Auto-selected CPU fallback: {fallback_reason}.",
        gpu=gpu,
        warnings=warnings,
    )


def release_memory() -> None:
    """Explicitly trigger garbage collection between heavy inference stages."""
    gc.collect()
