"""Phase 6 schemas for AI Story Director editorial plans and hierarchical VOD chunking."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EditorialDecisionType = Literal["keep", "shorten", "remove", "review"]

EditorialBeatRole = Literal[
    "hook",
    "setup",
    "action",
    "payoff",
    "transition",
    "explanation",
    "climax",
    "outro",
    "downtime",
    "filler",
]

DirectorMode = Literal["offline_deterministic", "llm_assisted"]


class StoryChunkSummary(BaseModel):
    """Hierarchical chapter/chunk summary enabling coherent directing on 1–4 hour VODs."""

    chunk_index: int = Field(ge=1)
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    candidate_ids: list[str] = Field(default_factory=list)
    trim_ids: list[str] = Field(default_factory=list)
    highlight_density: float = Field(default=0.0, ge=0.0, le=1.0)
    summary: str = ""


class EditorialSegmentDecision(BaseModel):
    """Single explainable editorial decision referencing an indexed source block."""

    decision_id: str
    source_ref_id: str  # e.g., H0001, T0001, G0001 — never raw LLM frame math
    decision: EditorialDecisionType
    beat_role: EditorialBeatRole = "action"
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    original_start_seconds: float = Field(ge=0.0)
    original_end_seconds: float = Field(ge=0.0)
    target_order: int = Field(default=0, ge=0)
    priority_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    do_not_fragment: bool = False
    reason: str = ""
    transcript_excerpt: str = ""

    @property
    def planned_duration_seconds(self) -> float:
        if self.decision == "remove":
            return 0.0
        return max(0.0, self.end_seconds - self.start_seconds)

    @property
    def original_duration_seconds(self) -> float:
        return max(0.0, self.original_end_seconds - self.original_start_seconds)


class EditorialPlanManifest(BaseModel):
    """Cached, structured Phase 6 editorial plan feeding Phase 7 Rough-Cut Manifest Builder."""

    schema_version: str = "6.0.0"
    media_id: str
    created_at: str
    source_path: str
    working_video_path: str
    profile_name: str
    pacing_style: str
    director_mode: DirectorMode = "offline_deterministic"
    llm_provider: str | None = None
    llm_model: str | None = None
    user_instruction: str = ""
    source_duration_seconds: float = Field(ge=0.0)
    target_duration_seconds: float | None = None
    planned_output_duration_seconds: float = Field(default=0.0, ge=0.0)
    compression_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    narrative_summary: str = ""
    chunk_summaries: list[StoryChunkSummary] = Field(default_factory=list)
    decisions: list[EditorialSegmentDecision] = Field(default_factory=list)
    kept_count: int = 0
    shortened_count: int = 0
    removed_count: int = 0
    review_count: int = 0
    estimated_cuts_per_minute: float = 0.0
    pacing_within_budget: bool = True
    elapsed_seconds: float = 0.0
    cache_dir: str
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
