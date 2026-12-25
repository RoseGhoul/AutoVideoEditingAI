"""Hardware resource management, CUDA DLL registration, and GPU/CPU device selection."""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import urllib.request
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


class SystemMemorySnapshot(BaseModel):
    """Live host RAM and current Python process memory footprint (MiB)."""

    total_ram_mb: float = 0.0
    available_ram_mb: float = 0.0
    ram_used_pct: float = 0.0
    process_rss_mb: float = 0.0
    process_peak_rss_mb: float = 0.0
    cpu_count: int = 1


class WorkspaceStorageSummary(BaseModel):
    """Disk usage breakdown across Auto Video Editing AI workspace directories."""

    workspace_root: str
    cache_mb: float = 0.0
    exports_mb: float = 0.0
    profiles_mb: float = 0.0
    logs_mb: float = 0.0
    total_mb: float = 0.0
    media_cache_folders: int = 0


class CachePruneReport(BaseModel):
    """Safe, non-destructive workspace cache cleanup report (never touches raw footage or SQLite DBs)."""

    dry_run: bool = True
    scanned_media_folders: int = 0
    kept_media_folders: int = 0
    pruned_media_folders: list[str] = Field(default_factory=list)
    reclaimed_mb: float = 0.0
    protected_files: list[str] = Field(default_factory=list)


def query_system_memory() -> SystemMemorySnapshot:
    """Read host RAM and current process RSS/peak RSS using native OS APIs (zero extra deps)."""
    cpu_cnt = os.cpu_count() or 1
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))

            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            get_curr = ctypes.windll.kernel32.GetCurrentProcess
            get_curr.restype = ctypes.c_void_p
            get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
            get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            get_mem.restype = ctypes.c_int
            h_proc = get_curr()
            get_mem(h_proc, ctypes.byref(pmc), pmc.cb)

            return SystemMemorySnapshot(
                total_ram_mb=round(mem.ullTotalPhys / (1024 * 1024), 1),
                available_ram_mb=round(mem.ullAvailPhys / (1024 * 1024), 1),
                ram_used_pct=float(mem.dwMemoryLoad),
                process_rss_mb=round(pmc.WorkingSetSize / (1024 * 1024), 1),
                process_peak_rss_mb=round(pmc.PeakWorkingSetSize / (1024 * 1024), 1),
                cpu_count=cpu_cnt,
            )
        except Exception as exc:
            logger.debug("Windows memory query fallback: %s", exc)
    return SystemMemorySnapshot(cpu_count=cpu_cnt)


def unload_ollama_model(ollama_base_url: str, model_name: str, timeout_seconds: float = 2.5) -> bool:
    """Ask local Ollama to immediately evict a loaded model (`keep_alive=0`) to free RTX 3050 VRAM."""
    if not ollama_base_url or not model_name:
        return False
    url = ollama_base_url.rstrip("/") + "/api/generate"
    payload = json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def release_gpu_memory(
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
) -> dict[str, bool]:
    """Deterministically free host RAM and optional GPU/Ollama VRAM between heavy pipeline stages."""
    gc.collect()
    torch_cleared = False
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch_cleared = True
    except Exception:
        pass
    ollama_evicted = False
    if ollama_base_url and ollama_model:
        ollama_evicted = unload_ollama_model(ollama_base_url, ollama_model)
    return {"gc_collected": True, "torch_cuda_cleared": torch_cleared, "ollama_evicted": ollama_evicted}


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def compute_workspace_storage_summary(project_root: Path) -> WorkspaceStorageSummary:
    """Measure storage usage across workspace/cache, exports, profiles, and logs."""
    ws = project_root / "workspace"
    cache_dir = ws / "cache"
    exports_dir = ws / "exports"
    profiles_dir = ws / "profiles"
    logs_dir = ws / "logs"

    cache_b = _dir_size_bytes(cache_dir)
    exports_b = _dir_size_bytes(exports_dir)
    profiles_b = _dir_size_bytes(profiles_dir)
    logs_b = _dir_size_bytes(logs_dir)
    media_dirs = (
        [d for d in cache_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if cache_dir.is_dir()
        else []
    )
    return WorkspaceStorageSummary(
        workspace_root=str(ws),
        cache_mb=round(cache_b / (1024 * 1024), 2),
        exports_mb=round(exports_b / (1024 * 1024), 2),
        profiles_mb=round(profiles_b / (1024 * 1024), 2),
        logs_mb=round(logs_b / (1024 * 1024), 2),
        total_mb=round((cache_b + exports_b + profiles_b + logs_b) / (1024 * 1024), 2),
        media_cache_folders=len(media_dirs),
    )


def prune_workspace_cache(
    project_root: Path,
    *,
    max_age_days: float = 30.0,
    keep_recent_media: int = 3,
    dry_run: bool = True,
) -> CachePruneReport:
    """Safely prune stale per-media cache directories while strictly protecting SQLite DBs & profiles."""
    cache_dir = project_root / "workspace" / "cache"
    protected = [
        "asset_library.sqlite3",
        "personalization.sqlite3",
        "projects.sqlite3",
    ]
    if not cache_dir.is_dir():
        return CachePruneReport(dry_run=dry_run, protected_files=protected)

    media_dirs = [d for d in cache_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    # Sort newest-modified first so the most recent N media folders are always kept
    media_dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)

    now_ts = time.time()
    cutoff_seconds = max(0.0, float(max_age_days)) * 86400.0
    keep_n = max(0, int(keep_recent_media))

    pruned: list[str] = []
    reclaimed_bytes = 0
    for idx, folder in enumerate(media_dirs):
        if idx < keep_n:
            continue
        age_s = now_ts - folder.stat().st_mtime
        if age_s < cutoff_seconds:
            continue
        sz = _dir_size_bytes(folder)
        reclaimed_bytes += sz
        pruned.append(folder.name)
        if not dry_run:
            shutil.rmtree(folder, ignore_errors=True)

    return CachePruneReport(
        dry_run=dry_run,
        scanned_media_folders=len(media_dirs),
        kept_media_folders=len(media_dirs) - len(pruned),
        pruned_media_folders=pruned,
        reclaimed_mb=round(reclaimed_bytes / (1024 * 1024), 2),
        protected_files=protected,
    )
