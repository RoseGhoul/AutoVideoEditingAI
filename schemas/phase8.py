"""Phase 8 schemas for the Intelligent Subtitle Engine (remapped cues, styles, sync verification)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SubtitleStyleName = Literal[
    "youtube_clean",
    "gaming_punchy",
    "shorts_dynamic",
    "tutorial_clear",
]


class SubtitleStylePreset(BaseModel):
    """Configurable typography, segmentation, and emphasis rules for a subtitle style."""

    name: SubtitleStyleName
    display_name: str
    font_family: str = "Montserrat"
    font_size: int = Field(default=54, ge=16, le=160)
    primary_color_hex: str = "#FFFFFF"
    highlight_color_hex: str = "#FFD43B"
    outline_color_hex: str = "#000000"
    outline_width: float = Field(default=3.0, ge=0.0, le=12.0)
    shadow_depth: float = Field(default=2.0, ge=0.0, le=12.0)
    max_chars_per_line: int = Field(default=38, ge=10, le=80)
    max_lines: int = Field(default=2, ge=1, le=3)
    max_words_per_cue: int = Field(default=10, ge=2, le=25)
    min_cue_duration_seconds: float = Field(default=0.75, ge=0.2, le=3.0)
    max_cue_duration_seconds: float = Field(default=4.5, ge=1.0, le=10.0)
    pause_split_seconds: float = Field(default=0.45, ge=0.1, le=2.0)
    max_chars_per_second: float = Field(default=22.0, ge=10.0, le=45.0)
    uppercase_emphasis: bool = False
    show_speaker_prefix: bool = False
    margin_v: int = Field(default=70, ge=10, le=600)


class RemappedWord(BaseModel):
    """A single word timestamp remapped from raw source coordinates to edited timeline coordinates."""

    word: str
    source_start: float = Field(ge=0.0)
    source_end: float = Field(ge=0.0)
    output_start: float = Field(ge=0.0)
    output_end: float = Field(ge=0.0)
    clip_id: str
    speaker_label: str = "HOST"
    probability: float = Field(default=1.0, ge=0.0, le=1.0)
    emphasized: bool = False
    emphasis_reason: str = ""


class SubtitleCue(BaseModel):
    """Readable, cut-aligned subtitle cue ready for SRT, ASS, and Fusion Text+ export."""

    cue_index: int = Field(ge=1)
    clip_id: str
    speaker_label: str = "HOST"
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)
    text: str
    lines: list[str] = Field(default_factory=list)
    highlighted_words: list[str] = Field(default_factory=list)
    words: list[RemappedWord] = Field(default_factory=list)
    chars_per_second: float = Field(default=0.0, ge=0.0)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class SubtitleSyncValidation(BaseModel):
    """Deterministic synchronization check verifying cues against the edited Phase 7 timeline."""

    is_valid: bool
    total_cues: int = 0
    out_of_bounds_count: int = 0
    overlap_count: int = 0
    cut_boundary_crossing_count: int = 0
    high_cps_warning_count: int = 0
    max_observed_cps: float = 0.0
    issues: list[str] = Field(default_factory=list)


class ResolveSubtitleImportResult(BaseModel):
    """Observed result of importing generated subtitles into DaVinci Resolve Studio."""

    attempted: bool = False
    connected: bool = False
    project_name: str | None = None
    timeline_name: str | None = None
    srt_imported_to_media_pool: bool = False
    subtitle_track_added: bool = False
    subtitle_items_placed: int = 0
    fusion_template_exported: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class SubtitleManifest(BaseModel):
    """Cached, versioned Phase 8 Intelligent Subtitle Manifest."""

    schema_version: str = "8.0.0"
    created_at: str
    media_id: str
    source_path: str
    profile_name: str
    style_name: SubtitleStyleName
    source_duration_seconds: float = Field(ge=0.0)
    edited_duration_seconds: float = Field(ge=0.0)
    total_source_words: int = Field(default=0, ge=0)
    retained_words: int = Field(default=0, ge=0)
    dropped_cut_words: int = Field(default=0, ge=0)
    highlighted_word_count: int = Field(default=0, ge=0)
    cues: list[SubtitleCue] = Field(default_factory=list)
    sync_validation: SubtitleSyncValidation
    srt_path: str | None = None
    ass_path: str | None = None
    fusion_template_path: str | None = None
    resolve_import: ResolveSubtitleImportResult | None = None
    elapsed_seconds: float = 0.0
    cache_dir: str = ""
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
