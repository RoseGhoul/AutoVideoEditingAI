"""Phase 0 schemas for DaVinci Resolve validation and multi-track audio groundwork."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class ClipRange(BaseModel):
    """Frame-accurate source clip range using DaVinci Resolve 19.1.2's verified half-open [start, end) convention.

    Empirically verified on DaVinci Resolve Studio 19.1.2.3:
    `AppendToTimeline` with `startFrame=319, endFrame=498` produces a 179-frame clip (`498 - 319`).
    """

    start_frame: int = Field(ge=0)
    end_frame: int = Field(gt=0)
    label: str = ""

    @model_validator(mode="after")
    def _validate_order(self) -> "ClipRange":
        if self.end_frame <= self.start_frame:
            raise ValueError(
                f"end_frame ({self.end_frame}) must be > start_frame ({self.start_frame})"
            )
        return self

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame


class AudioTrackMapping(BaseModel):
    """Represents a single logical audio track reported by DaVinci Resolve."""

    track_index: int = Field(ge=1)
    track_type: str = "Unknown"
    channel_indices: list[int] = Field(default_factory=list)
    muted: bool = False
    role: str = "unclassified"


class ClipAudioInspection(BaseModel):
    """Multi-track audio structure extracted from Resolve's `GetAudioMapping()`."""

    embedded_audio_channels: int = Field(default=0, ge=0)
    linked_audio_count: int = Field(default=0, ge=0)
    tracks: list[AudioTrackMapping] = Field(default_factory=list)
    raw_mapping: dict[str, Any] = Field(default_factory=dict)

    @property
    def track_count(self) -> int:
        return len(self.tracks)

    @property
    def is_multitrack(self) -> bool:
        return len(self.tracks) > 1


class MediaIntegritySnapshot(BaseModel):
    """Cryptographic integrity snapshot proving source footage is untouched."""

    path: str
    size_bytes: int = Field(ge=0)
    mtime_ns: int
    sha256: str


class ResolvePingResult(BaseModel):
    """Result of probing DaVinci Resolve via the isolated Python bridge."""

    connected: bool
    product_name: str | None = None
    version_string: str | None = None
    version_fields: list[Any] = Field(default_factory=list)
    current_page: str | None = None
    bridge_python_version: str | None = None
    bridge_python_executable: str | None = None
    error: str | None = None


class TimelineItemSummary(BaseModel):
    """Observed item placed on a Resolve timeline track."""

    track_type: str
    track_index: int
    name: str
    start_frame: float
    end_frame: float
    duration_frames: float
    source_start_frame: int | None = None
    source_end_frame: int | None = None
    linked_item_count: int = 0


class TrackSummary(BaseModel):
    """Summary of an individual Resolve video/audio/subtitle track."""

    track_type: str
    track_index: int
    name: str = ""
    sub_type: str = ""
    enabled: bool = True
    item_count: int = 0


class InterchangeValidationResult(BaseModel):
    """Result of validating `MediaPool.ImportTimelineFromFile` (FCPXML 1.10)."""

    attempted: bool = False
    format: str = "fcpxml_1_10"
    file_path: str | None = None
    imported_timeline_name: str | None = None
    success: bool = False
    video_item_count: int = 0
    audio_track_count: int = 0
    error: str | None = None


class SyncValidationSummary(BaseModel):
    """Deterministic checks for timeline duration and audio-video synchronization."""

    expected_video_clips: int
    observed_video_clips: int
    expected_total_frames: int
    observed_timeline_duration_frames: int
    duration_matches_expected: bool
    audio_track_count: int
    audio_items_per_track: dict[int, int] = Field(default_factory=dict)
    av_aligned_all_clips: bool
    discrepancies: list[str] = Field(default_factory=list)


class Phase0RunReport(BaseModel):
    """Complete structured evidence report for a Phase 0 Resolve prototype run."""

    schema_version: str = "0.1.0"
    success: bool
    project_name: str | None = None
    timeline_name: str | None = None
    resolve_info: ResolvePingResult
    source_media_path: str
    clip_properties: dict[str, Any] = Field(default_factory=dict)
    audio_inspection: ClipAudioInspection = Field(default_factory=ClipAudioInspection)
    requested_ranges: list[ClipRange] = Field(default_factory=list)
    tracks: list[TrackSummary] = Field(default_factory=list)
    timeline_items: list[TimelineItemSummary] = Field(default_factory=list)
    sync_validation: SyncValidationSummary | None = None
    interchange_validation: InterchangeValidationResult | None = None
    integrity_before: MediaIntegritySnapshot | None = None
    integrity_after: MediaIntegritySnapshot | None = None
    source_media_untouched: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
