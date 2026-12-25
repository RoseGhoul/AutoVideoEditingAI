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

SegmentIntent = Literal[
    "funny_fail",
    "shock_wtf",
    "hype_clutch",
    "genuine_laugh",
    "boss_panic",
    "banter_humor",
    "normal_callout",
]


class VerifiedSegmentContext(BaseModel):
    """Subtitle Verifier output for a single transcript segment: repaired English + editorial context."""

    segment_id: str
    track_index: int = Field(default=1, ge=1)
    speaker_label: str = "HOST"
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    original_text: str
    verified_text: str
    pass_candidates: dict[str, str] = Field(default_factory=dict)
    was_modified: bool = False
    was_dropped: bool = False
    winning_pass: str = "pass_1"
    pass_agreement_score: float = Field(default=1.0, ge=0.0, le=1.0)
    repair_notes: list[str] = Field(default_factory=list)
    intent: SegmentIntent = "normal_callout"
    emotion: str = "neutral"
    sfx_eligible: bool = False
    sfx_tone: str | None = None
    sfx_query: str = ""
    sfx_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    sfx_trigger_time: float | None = None
    context_note: str = ""
    has_laugh_cue: bool = False


class NonSpeechCue(BaseModel):
    """Verified YouTube-style non-speech expression cue (`[laughs]`, `[inaudible]`, `[sighs]`, `[gasps]`, `[screams]`)."""

    cue_type: Literal["laughs", "screams", "inaudible", "mumbles", "sighs", "gasps"] = "laughs"
    text: str = "[laughs]"
    source_start: float = Field(ge=0.0)
    source_end: float = Field(ge=0.0)
    track_index: int = Field(default=1, ge=1)
    speaker_label: str = "HOST"
    intensity: float = Field(default=0.7, ge=0.0, le=1.0)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class VerifiedTranscriptReport(BaseModel):
    """Cached output of the Subtitle Verifier Agent: verified English + video context for Phase 8 & 9."""

    schema_version: str = "8.2.0"
    created_at: str
    media_id: str
    source_path: str
    verifier_mode: Literal["deterministic", "llm_assisted"] = "deterministic"
    llm_provider: str | None = None
    llm_model: str | None = None
    game_or_topic: str = "Gameplay Commentary"
    game_pack_id: str = "generic_gaming"
    context_summary: str = ""
    glossary_terms: list[str] = Field(default_factory=list)
    extraction_passes_reconciled: int = Field(default=1, ge=1)
    pass_selection_counts: dict[str, int] = Field(default_factory=dict)
    total_segments: int = 0
    verified_segments_count: int = 0
    dropped_hallucination_count: int = 0
    repairs_applied: int = 0
    laughs_injected: int = 0
    expressions_injected: dict[str, int] = Field(default_factory=dict)
    sfx_eligible_count: int = 0
    segments: list[VerifiedSegmentContext] = Field(default_factory=list)
    non_speech_cues: list[NonSpeechCue] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    cache_dir: str = ""
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)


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
    segment_id: str = ""
    track_index: int = Field(default=1, ge=1)
    speaker_label: str = "HOST"
    probability: float = Field(default=1.0, ge=0.0, le=1.0)
    emphasized: bool = False
    emphasis_reason: str = ""


class SubtitleCue(BaseModel):
    """Readable, cut-aligned subtitle cue ready for SRT, ASS, and Fusion Text+ export."""

    cue_index: int = Field(ge=1)
    clip_id: str
    track_index: int = Field(default=1, ge=1)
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

    schema_version: str = "8.1.0"
    created_at: str
    media_id: str
    source_path: str
    profile_name: str
    style_name: SubtitleStyleName
    language_mode: str = "english"
    verified_context_used: bool = False
    laughs_injected: int = Field(default=0, ge=0)
    source_duration_seconds: float = Field(ge=0.0)
    edited_duration_seconds: float = Field(ge=0.0)
    total_source_words: int = Field(default=0, ge=0)
    retained_words: int = Field(default=0, ge=0)
    dropped_cut_words: int = Field(default=0, ge=0)
    highlighted_word_count: int = Field(default=0, ge=0)
    cues: list[SubtitleCue] = Field(default_factory=list)
    sync_validation: SubtitleSyncValidation
    srt_path: str | None = None
    per_track_srt_paths: dict[int, str] = Field(default_factory=dict)
    ass_path: str | None = None
    fusion_template_path: str | None = None
    resolve_import: ResolveSubtitleImportResult | None = None
    elapsed_seconds: float = 0.0
    cache_dir: str = ""
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
