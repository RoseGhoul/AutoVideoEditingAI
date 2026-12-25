"""Phase 14 Hardware Benchmarking & Telemetry Profiler (CPU, RAM, RTX 3050 VRAM, Storage & Pipeline Timing)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from core.config import AppConfig
from core.orchestrator import PipelineOrchestrator, ProjectStore
from core.resource_manager import (
    GpuSnapshot,
    SystemMemorySnapshot,
    WorkspaceStorageSummary,
    compute_workspace_storage_summary,
    query_nvidia_gpu,
    query_system_memory,
    release_gpu_memory,
)
from schemas.phase13 import ProjectConfigSpec


class StageBenchmarkMetric(BaseModel):
    stage_name: str
    label: str
    status: str
    elapsed_seconds: float = 0.0
    message: str = ""


class HardwareBenchmarkReport(BaseModel):
    """Structured V1.0 hardware, memory, VRAM, storage, and 7-stage pipeline benchmark report."""

    schema_version: str = "14.0.0"
    created_at: str
    source_video_path: str
    profile_name: str
    preset_name: str
    total_elapsed_seconds: float = 0.0
    gpu_before: GpuSnapshot
    gpu_after: GpuSnapshot
    memory_before: SystemMemorySnapshot
    memory_after: SystemMemorySnapshot
    storage: WorkspaceStorageSummary
    stages: list[StageBenchmarkMetric] = Field(default_factory=list)
    passed: bool = False
    notes: list[str] = Field(default_factory=list)


def run_pipeline_benchmark(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    *,
    profile_name: str = "gameplay",
    preset_name: str = "balanced",
    target_duration_seconds: float | None = 600.0,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
    temp_db_dir: Path | None = None,
) -> HardwareBenchmarkReport:
    """Benchmark the full 7-stage orchestrator on real footage and capture live hardware telemetry."""
    gpu_before = query_nvidia_gpu()
    mem_before = query_system_memory()

    db_dir = temp_db_dir or (project_root / "workspace" / "cache")
    bench_db = db_dir / "_benchmark_projects.sqlite3"
    if bench_db.exists():
        bench_db.unlink()

    store = ProjectStore(bench_db)
    orch = PipelineOrchestrator(project_root=project_root, config=config, store=store)
    proj = store.create(
        f"Benchmark_{source_path.stem}",
        ProjectConfigSpec(
            source_video_path=str(source_path),
            profile_name=profile_name,
            creative_preset=preset_name,
            target_duration_seconds=target_duration_seconds,
            track_role_overrides=track_role_overrides or {},
            auto_fix_qa=True,
        ),
    )

    t0 = time.perf_counter()
    finished = orch.start_job(
        proj.project_id,
        resume_from_checkpoint=not force,
        force=force,
        synchronous=True,
    )
    total_elapsed = round(time.perf_counter() - t0, 3)

    release_gpu_memory()
    gpu_after = query_nvidia_gpu()
    mem_after = query_system_memory()
    storage = compute_workspace_storage_summary(project_root)

    stages = [
        StageBenchmarkMetric(
            stage_name=cp.stage_name,
            label=cp.label,
            status=cp.status,
            elapsed_seconds=cp.elapsed_seconds,
            message=cp.message,
        )
        for cp in finished.job.checkpoints
    ]
    if bench_db.exists():
        bench_db.unlink()

    notes = [
        f"Peak process RSS: {mem_after.process_peak_rss_mb:.1f} MiB on {mem_after.total_ram_mb:.0f} MiB host RAM ({mem_after.cpu_count} logical CPUs).",
        f"GPU: {gpu_after.name or 'CPU-only'} ({gpu_after.free_vram_mb}/{gpu_after.total_vram_mb} MiB free VRAM).",
        f"Workspace footprint: {storage.total_mb:.1f} MiB ({storage.media_cache_folders} cached media folder(s)).",
    ]
    return HardwareBenchmarkReport(
        created_at=datetime.now(timezone.utc).isoformat(),
        source_video_path=str(source_path),
        profile_name=profile_name,
        preset_name=preset_name,
        total_elapsed_seconds=total_elapsed,
        gpu_before=gpu_before,
        gpu_after=gpu_after,
        memory_before=mem_before,
        memory_after=mem_after,
        storage=storage,
        stages=stages,
        passed=finished.job.status == "completed",
        notes=notes,
    )
