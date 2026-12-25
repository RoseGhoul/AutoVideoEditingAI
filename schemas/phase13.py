"""Phase 13 schemas for Project Management, Checkpointed Pipeline Orchestration, Manual Overrides, and Studio API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

JobStatus = Literal["idle", "queued", "running", "completed", "failed", "cancelled"]
StageStatus = Literal["pending", "running", "completed", "skipped", "failed", "cancelled"]

PIPELINE_STAGE_ORDER: tuple[str, ...] = (
    "multimodal_fusion",
    "story_director",
    "rough_cut",
    "subtitles",
    "memes_sfx",
    "creative_polish",
    "quality_audit",
)


class StageCheckpoint(BaseModel):
    """Persistent checkpoint state for one stage of a project's end-to-end editing run."""

    stage_name: str
    label: str
    status: StageStatus = "pending"
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_seconds: float = 0.0
    message: str = ""
    artifact_path: str | None = None


class ManualOverrideRecord(BaseModel):
    """User manual override applied to an AI clip, SFX placement, or Human Review item in the UI."""

    override_id: str
    created_at: str
    target_type: Literal["clip", "highlight", "sfx", "human_review", "style"]
    target_id: str
    action: Literal["approve", "reject", "extend", "shorten", "block_sfx", "prefer_sfx", "resolve_review"]
    delta_seconds: float = 0.0
    note: str = ""


class ProjectConfigSpec(BaseModel):
    """User-editable configuration for a video editing project."""

    source_video_path: str
    profile_name: str = "gameplay"
    creative_preset: str | None = None
    subtitle_style: str | None = None
    target_duration_seconds: float | None = Field(default=None, gt=0.0)
    keep_full_video: bool = False
    effect_intensity: float | None = Field(default=None, ge=0.0, le=1.5)
    user_instruction: str = ""
    personal_profile_id: str = "default"
    director_provider: str | None = None
    track_role_overrides: dict[int, str] = Field(default_factory=dict)
    ocr_enabled: bool = True
    auto_fix_qa: bool = True
    max_qa_iterations: int = Field(default=3, ge=1, le=5)


class ProjectJobState(BaseModel):
    """Live execution progress, cancellation state, and checkpoint ledger for a project."""

    job_id: str | None = None
    status: JobStatus = "idle"
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    current_stage: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    logs: list[str] = Field(default_factory=list)
    checkpoints: list[StageCheckpoint] = Field(default_factory=list)


class ProjectResultsSummary(BaseModel):
    """Lightweight summary & cached artifact pointers produced by the orchestrator for UI display."""

    media_id: str = ""
    source_duration_seconds: float = 0.0
    edited_duration_seconds: float = 0.0
    candidate_count: int = 0
    clip_count: int = 0
    subtitle_cue_count: int = 0
    sfx_placed_count: int = 0
    visual_fx_count: int = 0
    qa_initial_score: float | None = None
    qa_final_score: float | None = None
    qa_passed: bool | None = None
    qa_fixes_applied: int = 0
    human_review_count: int = 0
    narrative_summary: str = ""
    cache_dir: str = ""
    edm_path: str | None = None
    corrected_edm_path: str | None = None
    audit_report_md_path: str | None = None
    srt_path: str | None = None
    per_track_srt_paths: dict[int, str] = Field(default_factory=dict)
    preview_mp4_path: str | None = None
    last_resolve_project: str | None = None
    last_resolve_timeline: str | None = None


class ProjectRecord(BaseModel):
    """Complete persisted Studio project containing config, job checkpoints, results, and user overrides."""

    schema_version: str = "13.0.0"
    project_id: str
    name: str
    created_at: str
    updated_at: str
    config: ProjectConfigSpec
    job: ProjectJobState = Field(default_factory=ProjectJobState)
    results: ProjectResultsSummary = Field(default_factory=ProjectResultsSummary)
    overrides: list[ManualOverrideRecord] = Field(default_factory=list)


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    config: ProjectConfigSpec


class UpdateProjectConfigRequest(BaseModel):
    name: str | None = None
    config: ProjectConfigSpec | None = None


class RunJobRequest(BaseModel):
    resume_from_checkpoint: bool = True
    force: bool = False


class ApplyOverrideRequest(BaseModel):
    target_type: Literal["clip", "highlight", "sfx", "human_review", "style"]
    target_id: str
    action: Literal["approve", "reject", "extend", "shorten", "block_sfx", "prefer_sfx", "resolve_review"]
    delta_seconds: float = 0.0
    note: str = ""
    record_personalization: bool = True


class ExportActionRequest(BaseModel):
    project_name: str | None = None
    timeline_name: str | None = None
    use_corrected_edm: bool = True


class SystemCapabilitiesResponse(BaseModel):
    """Environment capabilities & dropdown options exposed to the Studio frontend."""

    app_version: str = "1.0.0"
    project_root: str
    profiles: list[str]
    subtitle_styles: list[str]
    creative_presets: list[str]
    personal_profiles: list[str]
    llm_providers: list[str]
    ollama_available: bool = False
    ollama_models: list[str] = Field(default_factory=list)
    gpu_name: str | None = None
    default_browse_dirs: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
