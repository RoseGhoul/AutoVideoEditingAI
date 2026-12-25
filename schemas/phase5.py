"""Phase 5 schemas for configurable editing profiles, unified multimodal events, and ranked highlights."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PacingStyle = Literal["immersive", "balanced", "fast", "shorts"]
ModalityKind = Literal["transcript", "audio", "visual"]
CandidateAction = Literal["highlight", "keep", "trim_candidate"]


class ProfileWeights(BaseModel):
    vocal_excitement: float = Field(default=0.25, ge=0.0, le=2.0)
    game_audio_intensity: float = Field(default=0.20, ge=0.0, le=2.0)
    transcript_importance: float = Field(default=0.20, ge=0.0, le=2.0)
    visual_activity: float = Field(default=0.25, ge=0.0, le=2.0)
    hud_ocr_significance: float = Field(default=0.10, ge=0.0, le=2.0)
    cross_modal_synergy: float = Field(default=0.20, ge=0.0, le=2.0)


class CreativeTasteConfig(BaseModel):
    """Profile-specific Taste Rules controlling meme/SFX restraint, cooldowns, and forbidden contexts."""

    allow_sfx: bool = True
    allow_memes: bool = True
    max_sfx_per_minute: float = Field(default=2.5, ge=0.0, le=20.0)
    max_memes_per_minute: float = Field(default=1.0, ge=0.0, le=10.0)
    sfx_cooldown_seconds: float = Field(default=12.0, ge=1.0, le=120.0)
    same_asset_cooldown_seconds: float = Field(default=90.0, ge=5.0, le=600.0)
    min_match_score: float = Field(default=0.40, ge=0.05, le=1.2)
    max_sfx_duration_seconds: float = Field(default=4.5, ge=0.5, le=20.0)
    never_place_during: list[str] = Field(
        default_factory=lambda: ["cutscene", "tutorial_step", "whisper_tension"]
    )
    youtube_safe_only: bool = True


class EditingProfile(BaseModel):
    """Configurable editing profile including immersion, cut-density, and creative taste guardrails."""

    name: str
    display_name: str = ""
    description: str = ""
    pacing_style: PacingStyle = "balanced"
    min_shot_duration_seconds: float = Field(default=4.0, ge=0.5, le=120.0)
    max_cuts_per_minute: float = Field(default=10.0, ge=0.5, le=60.0)
    bridge_gap_seconds: float = Field(default=3.5, ge=0.0, le=60.0)
    setup_pad_seconds: float = Field(default=3.0, ge=0.0, le=30.0)
    payoff_pad_seconds: float = Field(default=2.5, ge=0.0, le=30.0)
    candidate_score_threshold: float = Field(default=0.38, ge=0.05, le=0.95)
    redundancy_penalty_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    preserve_do_not_fragment: bool = True
    weights: ProfileWeights = Field(default_factory=ProfileWeights)
    visual_plugins: list[str] = Field(default_factory=lambda: ["generic_gameplay", "fps_hud"])
    creative_taste: CreativeTasteConfig = Field(default_factory=CreativeTasteConfig)


class UnifiedTimelineEvent(BaseModel):
    """Normalized multimodal event synchronized on the common source timeline."""

    unified_id: str
    modality: ModalityKind
    source_event_id: str
    event_type: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    peak_seconds: float = Field(ge=0.0)
    intensity: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    do_not_fragment: bool = False
    speaker_label: str = ""
    summary: str = ""


class ModalityScoreBreakdown(BaseModel):
    vocal_excitement: float = Field(default=0.0, ge=0.0, le=1.0)
    game_audio_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    transcript_importance: float = Field(default=0.0, ge=0.0, le=1.0)
    visual_activity: float = Field(default=0.0, ge=0.0, le=1.0)
    hud_ocr_significance: float = Field(default=0.0, ge=0.0, le=1.0)
    cross_modal_synergy: float = Field(default=0.0, ge=0.0, le=1.0)
    redundancy_penalty: float = Field(default=0.0, ge=0.0, le=1.0)


class CandidateHighlight(BaseModel):
    """Ranked candidate highlight or protected arc with setup/action/payoff boundaries."""

    candidate_id: str
    rank: int = Field(ge=1)
    action: CandidateAction = "highlight"
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    core_start_seconds: float = Field(ge=0.0)
    core_end_seconds: float = Field(ge=0.0)
    score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    modalities_present: list[ModalityKind] = Field(default_factory=list)
    do_not_fragment: bool = False
    mandatory_context: bool = False
    breakdown: ModalityScoreBreakdown = Field(default_factory=ModalityScoreBreakdown)
    contributing_event_ids: list[str] = Field(default_factory=list)
    transcript_excerpt: str = ""
    explanation: str = ""

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class TrimCandidate(BaseModel):
    """Low-value downtime segment (loading screen, dead menu, prolonged silence) eligible for trimming."""

    trim_id: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class MultimodalFusionManifest(BaseModel):
    """Cached, unified Phase 5 multimodal timeline & ranked candidate highlight manifest."""

    schema_version: str = "5.0.0"
    media_id: str
    created_at: str
    source_path: str
    working_video_path: str
    profile_name: str
    pacing_style: PacingStyle
    duration_seconds: float = Field(ge=0.0)
    modalities_available: list[ModalityKind] = Field(default_factory=list)
    unified_events: list[UnifiedTimelineEvent] = Field(default_factory=list)
    candidates: list[CandidateHighlight] = Field(default_factory=list)
    trim_candidates: list[TrimCandidate] = Field(default_factory=list)
    protected_arc_count: int = 0
    estimated_keep_seconds: float = 0.0
    estimated_keep_ratio: float = 0.0
    elapsed_seconds: float = 0.0
    cache_dir: str
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
