"""Phase 7 schemas for the Structured Edit Decision Manifest (EDM), validation, and Resolve rough-cut execution."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from schemas.phase0 import (
    ClipAudioInspection,
    MediaIntegritySnapshot,
    ResolvePingResult,
    SyncValidationSummary,
    TimelineItemSummary,
    TrackSummary,
)
from schemas.phase5 import PacingStyle
from schemas.phase6 import EditorialBeatRole

ValidationSeverity = Literal["error", "warning"]
MarkerColor = Literal[
    "Blue",
    "Cyan",
    "Green",
    "Yellow",
    "Red",
    "Pink",
    "Purple",
    "Fuchsia",
    "Rose",
    "Lavender",
    "Sky",
    "Mint",
    "Lemon",
    "Sand",
    "Cocoa",
    "Cream",
]


class AudioTrackPlan(BaseModel):
    """Planned audio track routing and muting policy for DaVinci Resolve timelines."""

    track_index: int = Field(ge=1)
    role: str = "unclassified"
    resolve_track_name: str
    channels: int = Field(default=2, ge=1)
    enabled_on_timeline: bool = True
    is_redundant_mix: bool = False
    reason: str = ""


class EditDecisionClip(BaseModel):
    """Single frame-accurate rough-cut clip with distinct source and output coordinate systems.

    Uses DaVinci Resolve Studio's verified half-open [start_frame, end_frame) frame convention.
    """

    clip_id: str
    order_index: int = Field(ge=1)
    source_decision_id: str
    source_ref_id: str
    beat_role: EditorialBeatRole = "action"

    # Source media coordinate system (0-based relative to clip start)
    source_start_frame: int = Field(ge=0)
    source_end_frame: int = Field(gt=0)
    source_start_seconds: float = Field(ge=0.0)
    source_end_seconds: float = Field(gt=0.0)

    # Output timeline coordinate system (0-based relative to timeline start)
    output_start_frame: int = Field(ge=0)
    output_end_frame: int = Field(gt=0)
    output_start_seconds: float = Field(ge=0.0)
    output_end_seconds: float = Field(gt=0.0)

    video_track_index: int = Field(default=1, ge=1)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    priority_score: float = Field(default=0.5, ge=0.0, le=1.0)
    do_not_fragment: bool = False
    reason: str = ""
    transcript_excerpt: str = ""

    @model_validator(mode="after")
    def _validate_frames(self) -> "EditDecisionClip":
        if self.source_end_frame <= self.source_start_frame:
            raise ValueError(
                f"source_end_frame ({self.source_end_frame}) must be > source_start_frame ({self.source_start_frame})"
            )
        if self.output_end_frame <= self.output_start_frame:
            raise ValueError(
                f"output_end_frame ({self.output_end_frame}) must be > output_start_frame ({self.output_start_frame})"
            )
        return self

    @property
    def duration_frames(self) -> int:
        return self.source_end_frame - self.source_start_frame

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.output_end_seconds - self.output_start_seconds)


class TimelineMarkerSpec(BaseModel):
    """Editable timeline marker placed at an output timeline frame offset."""

    frame_offset: int = Field(ge=0)
    duration_frames: int = Field(default=1, ge=1)
    color: MarkerColor = "Blue"
    name: str
    note: str = ""


class ValidationIssue(BaseModel):
    """Individual deterministic validation finding before Resolve execution."""

    code: str
    severity: ValidationSeverity
    message: str
    clip_id: str | None = None


class EditManifestValidationResult(BaseModel):
    """Result of deterministic pre-execution validation of an EditDecisionManifest."""

    is_valid: bool
    error_count: int = 0
    warning_count: int = 0
    issues: list[ValidationIssue] = Field(default_factory=list)
    total_clips: int = 0
    expected_output_frames: int = 0
    expected_output_seconds: float = 0.0
    estimated_cuts_per_minute: float = 0.0


class EditDecisionManifest(BaseModel):
    """Versioned, validated Phase 7 Structured Edit Decision Manifest (EDM)."""

    schema_version: str = "7.0.0"
    created_at: str
    media_id: str
    source_path: str
    working_video_path: str

    # Source timing & frame-rate truth
    fps_num: int = Field(gt=0)
    fps_den: int = Field(gt=0)
    nominal_fps: float = Field(gt=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    total_source_frames: int = Field(gt=0)
    source_duration_seconds: float = Field(gt=0.0)
    source_start_timecode: str = "00:00:00:00"
    is_vfr: bool = False
    vfr_action: str = "none"

    # Editorial provenance
    profile_name: str
    pacing_style: PacingStyle = "balanced"
    director_mode: str = "offline_deterministic"
    llm_provider: str | None = None
    llm_model: str | None = None
    narrative_summary: str = ""
    target_duration_seconds: float | None = None

    # Track routing, clips & markers
    audio_tracks: list[AudioTrackPlan] = Field(default_factory=list)
    clips: list[EditDecisionClip] = Field(default_factory=list)
    markers: list[TimelineMarkerSpec] = Field(default_factory=list)

    # Summary metrics
    total_output_frames: int = Field(default=0, ge=0)
    total_output_seconds: float = Field(default=0.0, ge=0.0)
    compression_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    removed_decision_count: int = Field(default=0, ge=0)
    review_decision_count: int = Field(default=0, ge=0)
    merged_overlap_count: int = Field(default=0, ge=0)

    # Pre-execution validation
    validation: EditManifestValidationResult | None = None
    cache_dir: str = ""
    warnings: list[str] = Field(default_factory=list)


class RoughCutExecutionReport(BaseModel):
    """Complete evidence report for a Phase 7 automatic rough-cut run (dry-run or live Resolve)."""

    schema_version: str = "7.0.0"
    created_at: str
    dry_run: bool = False
    success: bool = False
    media_id: str
    profile_name: str
    source_media_path: str
    working_video_path: str

    # Artifacts written
    edm_path: str | None = None
    cut_report_md_path: str | None = None
    cut_report_json_path: str | None = None
    fcpxml_path: str | None = None

    # Pre-execution validation
    validation: EditManifestValidationResult

    # Live DaVinci Resolve execution results (populated when dry_run=False)
    project_name: str | None = None
    timeline_name: str | None = None
    resolve_info: ResolvePingResult | None = None
    audio_inspection: ClipAudioInspection | None = None
    tracks: list[TrackSummary] = Field(default_factory=list)
    timeline_items: list[TimelineItemSummary] = Field(default_factory=list)
    sync_validation: SyncValidationSummary | None = None
    markers_requested: int = 0
    markers_applied: int = 0
    muted_audio_tracks: list[int] = Field(default_factory=list)

    # Non-destructive verification
    integrity_before: MediaIntegritySnapshot | None = None
    integrity_after: MediaIntegritySnapshot | None = None
    source_media_untouched: bool = True

    elapsed_seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
