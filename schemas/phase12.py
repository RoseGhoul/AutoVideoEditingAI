"""Phase 12 schemas for Personalized Editing Intelligence (Feedback, Timeline Diffs, Preference Models, User Profiles)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

FeedbackTargetType = Literal[
    "highlight",
    "clip",
    "sfx",
    "meme",
    "vfx",
    "subtitle_style",
    "creative_preset",
    "pacing",
    "human_review",
]

FeedbackAction = Literal[
    "approve",
    "reject",
    "prefer",
    "dislike",
    "trim_extend",
    "trim_shorten",
    "override_style",
]

FeedbackSource = Literal[
    "explicit_cli",
    "human_review_queue",
    "timeline_diff",
    "ui_override",
]


class FeedbackRecord(BaseModel):
    """Single logged user preference signal (explicit approval/rejection or inferred from manual edit diffs)."""

    feedback_id: str
    created_at: str
    user_profile_id: str = "default"
    content_profile: str = "gameplay"
    media_id: str = ""
    target_type: FeedbackTargetType
    target_id: str
    action: FeedbackAction
    source: FeedbackSource = "explicit_cli"
    numeric_value: float | None = None
    text_value: str | None = None
    feature_vector: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    note: str = ""


class TimelineDiffSummary(BaseModel):
    """Summary of manual edits detected by diffing an AI-generated EDM against a user-modified EDM."""

    media_id: str
    user_profile_id: str = "default"
    content_profile: str = "gameplay"
    ai_clip_count: int = 0
    edited_clip_count: int = 0
    approved_untouched_count: int = 0
    rejected_deleted_count: int = 0
    extended_clip_count: int = 0
    shortened_clip_count: int = 0
    mean_duration_delta_seconds: float = 0.0
    inferred_records: list[FeedbackRecord] = Field(default_factory=list)


class PreferenceModelEvaluation(BaseModel):
    """Trained lightweight preference ranker weights + held-out validation metrics and activation gate."""

    model_version: str = "12.0.0"
    trained_at: str
    model_backend: str = "l2_logistic_numpy"
    total_samples: int = 0
    train_samples: int = 0
    val_samples: int = 0
    positive_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    val_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    val_roc_auc: float = Field(default=0.5, ge=0.0, le=1.0)
    baseline_roc_auc: float = Field(default=0.5, ge=0.0, le=1.0)
    auc_gain_vs_baseline: float = 0.0
    activated: bool = False
    activation_reason: str = ""
    feature_names: list[str] = Field(default_factory=list)
    feature_means: dict[str, float] = Field(default_factory=dict)
    feature_stds: dict[str, float] = Field(default_factory=dict)
    feature_weights: dict[str, float] = Field(default_factory=dict)
    bias: float = 0.0


class PersonalEditingProfile(BaseModel):
    """Reusable, inspectable user editing profile learned from explicit feedback and manual edit diffs."""

    schema_version: str = "12.0.0"
    profile_id: str = "default"
    display_name: str = "Default Personal Profile"
    created_at: str
    updated_at: str
    total_feedback_events: int = 0

    # Learned pacing preferences
    pacing_duration_multiplier: float = Field(default=1.0, ge=0.6, le=1.6)
    bridge_gap_multiplier: float = Field(default=1.0, ge=0.6, le=1.6)
    prefer_immersion: bool = False

    # Learned meme & SFX preferences
    sfx_frequency_multiplier: float = Field(default=1.0, ge=0.0, le=2.0)
    sfx_cooldown_delta_seconds: float = Field(default=0.0, ge=-8.0, le=30.0)
    preferred_sfx_ids: list[str] = Field(default_factory=list)
    blocked_sfx_ids: list[str] = Field(default_factory=list)
    tone_weight_deltas: dict[str, float] = Field(default_factory=dict)

    # Learned subtitle & creative effect preferences per content profile
    preferred_subtitle_styles: dict[str, str] = Field(default_factory=dict)
    preferred_creative_presets: dict[str, str] = Field(default_factory=dict)
    effect_intensity_overrides: dict[str, float] = Field(default_factory=dict)

    # Bounded interpretable modality weight multipliers (cold-start & fallback personalization)
    feature_weight_multipliers: dict[str, float] = Field(default_factory=dict)

    # Held-out validated lightweight highlight preference ranker
    preference_model: PreferenceModelEvaluation | None = None
    notes: list[str] = Field(default_factory=list)


class PersonalizationReport(BaseModel):
    """Structured report emitted by personalization training/evaluation or preview commands."""

    schema_version: str = "12.0.0"
    created_at: str
    profile: PersonalEditingProfile
    profile_path: str
    feedback_db_path: str
    top_positive_features: list[str] = Field(default_factory=list)
    top_negative_features: list[str] = Field(default_factory=list)
    reranked_preview: list[dict[str, Any]] = Field(default_factory=list)
