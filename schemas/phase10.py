"""Phase 10 schemas for Creative Editing (zooms, freeze frames, transitions, Fusion templates) and Audio Mixing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CreativePresetName = Literal[
    "subtle",
    "balanced",
    "hype",
    "clean_tutorial",
    "shorts_punchy",
]

VisualEffectType = Literal[
    "punch_zoom",
    "slow_zoom",
    "reframe_vertical",
    "freeze_frame",
    "impact_vignette",
]

TransitionType = Literal[
    "hard_cut",
    "cross_dissolve",
    "dip_to_black",
    "audio_j_cut",
]

ResolveEffectStrategy = Literal[
    "set_property",
    "v2_still_overlay",
    "fusion_template",
    "timeline_marker_and_preview",
]


class CreativePresetConfig(BaseModel):
    """User-configurable creative editing and audio mixing preset controlling effect intensity."""

    name: CreativePresetName
    display_name: str
    description: str = ""
    intensity_scale: float = Field(default=1.0, ge=0.0, le=1.5)
    allow_zooms: bool = True
    allow_freeze_frames: bool = True
    allow_transitions: bool = True
    allow_emphasis_vignette: bool = True
    allow_background_music: bool = True
    max_zooms_per_minute: float = Field(default=1.0, ge=0.0, le=6.0)
    max_freeze_frames_per_video: int = Field(default=2, ge=0, le=10)
    zoom_cooldown_seconds: float = Field(default=30.0, ge=2.0, le=300.0)
    max_zoom_factor: float = Field(default=1.18, ge=1.0, le=1.50)
    freeze_duration_seconds: float = Field(default=0.75, ge=0.25, le=2.5)
    dip_transition_min_source_gap_seconds: float = Field(default=150.0, ge=5.0, le=3600.0)
    dip_transition_duration_seconds: float = Field(default=0.40, ge=0.1, le=2.0)
    target_integrated_lufs: float = Field(default=-14.0, ge=-24.0, le=-8.0)
    dialogue_target_lufs: float = Field(default=-16.0, ge=-24.0, le=-10.0)
    game_bed_offset_db: float = Field(default=-8.0, ge=-24.0, le=0.0)
    music_bed_offset_db: float = Field(default=-18.0, ge=-32.0, le=-6.0)
    duck_depth_db: float = Field(default=-6.0, ge=-18.0, le=0.0)
    true_peak_limit_dbtp: float = Field(default=-1.5, ge=-6.0, le=-0.1)


class VisualEffectInstruction(BaseModel):
    """Validated visual creative effect scheduled on the edited Phase 7 output timeline."""

    effect_id: str
    effect_type: VisualEffectType
    clip_id: str
    output_start_seconds: float = Field(ge=0.0)
    output_end_seconds: float = Field(ge=0.0)
    output_start_frame: int = Field(ge=0)
    output_end_frame: int = Field(ge=0)
    zoom_factor: float = Field(default=1.0, ge=1.0, le=2.5)
    pan_x: float = Field(default=0.0, ge=-1.0, le=1.0)
    pan_y: float = Field(default=0.0, ge=-1.0, le=1.0)
    desaturate_amount: float = Field(default=0.0, ge=0.0, le=1.0)
    vignette_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    fusion_template_path: str | None = None
    freeze_still_path: str | None = None
    resolve_strategy: ResolveEffectStrategy = "set_property"
    intensity: float = Field(default=0.7, ge=0.0, le=1.0)
    reason: str = ""


class TransitionInstruction(BaseModel):
    """Validated transition planned at a cut boundary between two adjacent Phase 7 clips."""

    transition_id: str
    from_clip_id: str
    to_clip_id: str
    output_time_seconds: float = Field(ge=0.0)
    output_frame_offset: int = Field(ge=0)
    source_time_jump_seconds: float = Field(default=0.0, ge=0.0)
    transition_type: TransitionType = "hard_cut"
    duration_seconds: float = Field(default=0.0, ge=0.0, le=3.0)
    reason: str = ""


class TrackLoudnessMeasurement(BaseModel):
    """Measured loudness profile and calculated gain adjustment for a single audio track."""

    track_index: int = Field(ge=1)
    track_role: str = "unclassified"
    speaker_label: str = "AUDIO"
    measured_integrated_lufs: float = -24.0
    measured_rms_dbfs: float = -26.0
    measured_peak_dbfs: float = -6.0
    target_lufs: float = -16.0
    recommended_gain_db: float = Field(default=0.0, ge=-24.0, le=24.0)
    measurement_method: Literal["ffmpeg_loudnorm", "numpy_rms_estimate"] = "numpy_rms_estimate"


class DuckWindow(BaseModel):
    """Output-timeline span where background game audio or music ducks cleanly under speech/SFX."""

    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    target_bus: Literal["game_audio", "music", "both"] = "music"
    duck_db: float = Field(default=-6.0, ge=-24.0, le=0.0)
    trigger_reason: str = ""


class AudioMixPlan(BaseModel):
    """Validated Phase 10 audio normalization, voice/game balance, and ducking plan."""

    target_integrated_lufs: float = -14.0
    dialogue_target_lufs: float = -16.0
    true_peak_limit_dbtp: float = -1.5
    voice_gain_db: float = 0.0
    game_gain_db: float = 0.0
    music_gain_db: float = -18.0
    sfx_duck_depth_db: float = -5.5
    speech_music_duck_db: float = -6.0
    speech_game_duck_db: float = -3.0
    music_asset_path: str | None = None
    track_measurements: list[TrackLoudnessMeasurement] = Field(default_factory=list)
    duck_windows: list[DuckWindow] = Field(default_factory=list)
    processed_stems: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class ResolveCreativeEditResult(BaseModel):
    """Observed result of applying Phase 10 creative edits and audio stems in DaVinci Resolve Studio."""

    attempted: bool = False
    connected: bool = False
    project_name: str | None = None
    timeline_name: str | None = None
    zooms_requested: int = 0
    zooms_applied: int = 0
    freeze_frames_requested: int = 0
    freeze_frames_placed: int = 0
    transition_markers_placed: int = 0
    audio_stems_placed: int = 0
    fusion_templates_exported: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class CreativeEditManifest(BaseModel):
    """Cached, versioned Phase 10 Creative Editing & Audio Mixing Manifest (Milestone V0.5)."""

    schema_version: str = "10.0.0"
    created_at: str
    media_id: str
    source_path: str
    profile_name: str
    preset_name: CreativePresetName
    intensity_scale: float = Field(default=1.0, ge=0.0, le=1.5)
    edited_duration_seconds: float = Field(ge=0.0)
    visual_effects: list[VisualEffectInstruction] = Field(default_factory=list)
    transitions: list[TransitionInstruction] = Field(default_factory=list)
    audio_mix: AudioMixPlan
    fusion_templates: dict[str, str] = Field(default_factory=dict)
    resolve_result: ResolveCreativeEditResult | None = None
    preview_mp4_path: str | None = None
    elapsed_seconds: float = 0.0
    cache_dir: str = ""
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
