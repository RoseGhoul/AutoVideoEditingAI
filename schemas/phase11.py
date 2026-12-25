"""Phase 11 schemas for Independent Quality Assurance, Corrective Editing Plans, and Human Review."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AuditSeverity = Literal["critical", "high", "medium", "low"]

AuditCategory = Literal[
    "cut_boundary",
    "incomplete_sentence",
    "narrative_context",
    "subtitle_sync",
    "audio_mixing",
    "creative_overuse",
    "timeline_structure",
]

CorrectiveActionType = Literal[
    "extend_clip_end",
    "extend_clip_start",
    "remove_abrupt_clip",
    "drop_excess_sfx",
    "drop_excess_vfx",
    "clamp_audio_gain",
    "resync_subtitles",
    "flag_human_review",
]


class AuditFinding(BaseModel):
    """Single technical or editorial issue detected by the independent Quality Auditor."""

    finding_id: str
    severity: AuditSeverity
    category: AuditCategory
    target_id: str
    output_time_seconds: float = Field(default=0.0, ge=0.0)
    source_time_seconds: float = Field(default=0.0, ge=0.0)
    description: str
    auto_fixable: bool = False
    suggested_action: CorrectiveActionType = "flag_human_review"
    suggested_delta_seconds: float = 0.0
    suggested_value: float | None = None


class CorrectiveAction(BaseModel):
    """Structured corrective editing operation applied during a bounded self-correction pass."""

    action_id: str
    iteration: int = Field(default=1, ge=1)
    finding_id: str
    action_type: CorrectiveActionType
    target_id: str
    delta_seconds: float = 0.0
    new_value: float | None = None
    applied: bool = False
    reason: str = ""


class HumanReviewItem(BaseModel):
    """Low-confidence or ambiguous editorial decision queued for human approval/override."""

    review_id: str
    category: AuditCategory
    target_id: str
    output_time_seconds: float = Field(default=0.0, ge=0.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    prompt_question: str
    recommended_choice: str


class AuditIterationSummary(BaseModel):
    """Before/after quality snapshot recorded on each iteration of the bounded QA loop."""

    iteration: int = Field(ge=0)
    quality_score: float = Field(ge=0.0, le=100.0)
    critical_count: int = 0
    high_count: int = 0
    medium_count: int = 0
    low_count: int = 0
    actions_applied: int = 0


class QualityAuditManifest(BaseModel):
    """Cached, versioned Phase 11 Quality Assurance & Self-Correction Manifest."""

    schema_version: str = "11.0.0"
    created_at: str
    media_id: str
    source_path: str
    profile_name: str
    preset_name: str = "balanced"
    auto_fix_enabled: bool = True
    max_iterations: int = Field(default=3, ge=1, le=5)
    iterations_run: int = Field(default=0, ge=0)
    passed: bool = False
    initial_quality_score: float = Field(default=100.0, ge=0.0, le=100.0)
    final_quality_score: float = Field(default=100.0, ge=0.0, le=100.0)
    initial_findings: list[AuditFinding] = Field(default_factory=list)
    remaining_findings: list[AuditFinding] = Field(default_factory=list)
    corrective_actions: list[CorrectiveAction] = Field(default_factory=list)
    human_review_items: list[HumanReviewItem] = Field(default_factory=list)
    iteration_history: list[AuditIterationSummary] = Field(default_factory=list)
    corrected_edm_path: str | None = None
    audit_report_md_path: str | None = None
    elapsed_seconds: float = 0.0
    cache_dir: str = ""
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
