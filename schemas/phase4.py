"""Phase 4 schemas for visual sampling, scene/motion/HUD analysis, selective OCR, and VLM hooks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

VisualEventType = Literal[
    "scene_cut",
    "visual_action_burst",
    "hud_change",
    "loading_screen",
    "cinematic_cutscene",
    "static_or_menu",
    "ocr_keyword_hit",
    "tutorial_text_screen",
]


class HudRoiSpec(BaseModel):
    """Normalized [0, 1] Region of Interest for HUD / scoreboard / overlay monitoring."""

    name: str
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)


class OcrDetection(BaseModel):
    """Single OCR text detection extracted selectively from a sampled keyframe or HUD ROI."""

    time_seconds: float = Field(ge=0.0)
    frame_index: int = Field(ge=0)
    roi_name: str = "full_frame"
    text: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class VisualTimelinePoint(BaseModel):
    """Per-sampled-frame visual signal vector aligned to source timestamps."""

    time_seconds: float = Field(ge=0.0)
    frame_index: int = Field(ge=0)
    brightness: float = Field(default=0.0, ge=0.0, le=1.0)
    frame_diff: float = Field(default=0.0, ge=0.0, le=1.0)
    hist_diff: float = Field(default=0.0, ge=0.0, le=1.0)
    motion_score: float = Field(default=0.0, ge=0.0, le=1.0)
    hud_change_score: float = Field(default=0.0, ge=0.0, le=1.0)
    hud_roi_scores: dict[str, float] = Field(default_factory=dict)
    visual_activity: float = Field(default=0.0, ge=0.0, le=1.0)
    is_scene_cut: bool = False
    is_letterboxed: bool = False
    is_dark_frame: bool = False
    is_static: bool = False


class VisualEvent(BaseModel):
    """Detected visual or gameplay event with immersion/fragmentation guidance."""

    event_id: str = ""
    event_type: VisualEventType
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    peak_seconds: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    intensity: float = Field(ge=0.0, le=1.0)
    do_not_fragment: bool = False
    plugin_name: str = "generic_gameplay"
    roi_name: str = ""
    ocr_text: str = ""
    reason: str = ""

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class KeyframeReference(BaseModel):
    """Saved selective keyframe image for optional VLM inspection or user preview."""

    time_seconds: float = Field(ge=0.0)
    frame_index: int = Field(ge=0)
    image_path: str
    reason: str = ""


class VlmAnalysisSummary(BaseModel):
    """Outcome of optional cloud Vision-Language Model keyframe analysis (privacy-gated)."""

    attempted: bool = False
    provider: str | None = None
    keyframes_sent: int = 0
    skipped_reason: str | None = None
    notes: list[str] = Field(default_factory=list)


class VisualIntelligenceManifest(BaseModel):
    """Cached, standardized Phase 4 visual and gameplay event manifest."""

    schema_version: str = "4.0.0"
    media_id: str
    created_at: str
    source_path: str
    working_video_path: str
    sample_fps: float
    analysis_resolution: list[int] = Field(default_factory=lambda: [640, 360])
    enabled_plugins: list[str] = Field(default_factory=list)
    ocr_enabled: bool = True
    sampled_frames: int = 0
    scene_cut_count: int = 0
    timeline: list[VisualTimelinePoint] = Field(default_factory=list)
    events: list[VisualEvent] = Field(default_factory=list)
    ocr_detections: list[OcrDetection] = Field(default_factory=list)
    keyframes: list[KeyframeReference] = Field(default_factory=list)
    vlm_summary: VlmAnalysisSummary = Field(default_factory=VlmAnalysisSummary)
    total_events: int = 0
    elapsed_seconds: float = 0.0
    cache_dir: str
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
