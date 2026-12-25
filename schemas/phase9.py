"""Phase 9 schemas for the Meme & Sound-Effect Asset Library, semantic retrieval, and placement plans."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AssetCategory = Literal["sound_effect", "meme_video", "meme_image", "overlay", "music"]

EmotionalTone = Literal[
    "shock",
    "fail_death",
    "victory_hype",
    "funny_absurd",
    "combat_impact",
    "confusion",
    "awkward_pause",
    "tension_warning",
    "neutral",
]

CreativeDecisionAction = Literal["place", "skip"]


class AssetMetadata(BaseModel):
    """Structured metadata for a single reusable meme, sound effect, overlay, or music asset."""

    asset_id: str
    title: str
    filename: str
    file_path: str
    category: AssetCategory = "sound_effect"
    description: str = ""
    duration_seconds: float = Field(default=1.0, ge=0.0)
    emotional_tone: EmotionalTone = "neutral"
    intensity: float = Field(default=0.6, ge=0.0, le=1.0)
    suitable_contexts: list[str] = Field(default_factory=list)
    inappropriate_contexts: list[str] = Field(
        default_factory=lambda: ["cutscene", "tutorial_step", "stealth_tension", "serious_story"]
    )
    tags: list[str] = Field(default_factory=list)
    is_greenscreen: bool = False
    explicit_language: bool = False
    peak_dbfs: float = -6.0
    license_info: str = "user_local_asset"
    usage_restrictions: str = "verify_license_before_commercial_publish"


class AssetSearchHit(BaseModel):
    """Ranked semantic search hit returned by the local AssetLibrary."""

    asset: AssetMetadata
    semantic_score: float = Field(ge=0.0, le=1.0)
    tone_bonus: float = Field(default=0.0, ge=0.0, le=0.5)
    total_score: float = Field(ge=0.0, le=1.5)
    match_reason: str = ""


class ComedicBeatCandidate(BaseModel):
    """Candidate moment on the edited Phase 7 output timeline eligible for a meme or SFX accent."""

    beat_id: str
    clip_id: str
    output_time_seconds: float = Field(ge=0.0)
    output_frame_offset: int = Field(ge=0)
    source_time_seconds: float = Field(ge=0.0)
    trigger_type: str
    desired_tone: EmotionalTone = "funny_absurd"
    intensity: float = Field(default=0.6, ge=0.0, le=1.0)
    context_query: str
    context_summary: str
    blocked_context: str | None = None


class CreativePlacementDecision(BaseModel):
    """Validated Comedy Director decision (either placing a specific asset or choosing NO effect)."""

    decision_id: str
    beat_id: str
    clip_id: str
    action: CreativeDecisionAction
    asset_id: str | None = None
    asset_title: str | None = None
    asset_category: AssetCategory | None = None
    asset_file_path: str | None = None
    output_start_seconds: float = Field(ge=0.0)
    output_end_seconds: float = Field(ge=0.0)
    output_frame_offset: int = Field(ge=0)
    target_track_type: Literal["audio", "video"] = "audio"
    target_track_name: str = "A_AI_SFX"
    match_score: float = Field(default=0.0, ge=0.0, le=1.5)
    reason: str = ""


class ResolveCreativeImportResult(BaseModel):
    """Observed result of placing selected SFX / memes onto editable DaVinci Resolve tracks."""

    attempted: bool = False
    connected: bool = False
    project_name: str | None = None
    timeline_name: str | None = None
    sfx_track_index: int | None = None
    sfx_track_name: str | None = None
    meme_track_index: int | None = None
    assets_imported: int = 0
    sfx_requested: int = 0
    sfx_placed: int = 0
    memes_requested: int = 0
    memes_placed: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class CreativePlacementManifest(BaseModel):
    """Cached, versioned Phase 9 Meme & SFX placement plan and Resolve execution evidence."""

    schema_version: str = "9.0.0"
    created_at: str
    media_id: str
    source_path: str
    profile_name: str
    edited_duration_seconds: float = Field(ge=0.0)
    library_total_assets: int = Field(default=0, ge=0)
    youtube_safe_only: bool = True
    candidate_beats_evaluated: int = Field(default=0, ge=0)
    placed_sfx_count: int = Field(default=0, ge=0)
    placed_meme_count: int = Field(default=0, ge=0)
    skipped_beat_count: int = Field(default=0, ge=0)
    effective_sfx_per_minute: float = Field(default=0.0, ge=0.0)
    decisions: list[CreativePlacementDecision] = Field(default_factory=list)
    resolve_import: ResolveCreativeImportResult | None = None
    elapsed_seconds: float = 0.0
    cache_dir: str = ""
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
