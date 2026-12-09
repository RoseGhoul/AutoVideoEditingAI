"""Phase 3 schemas for vocal baselines, prosodic timelines, and acoustic event detection."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AudioEventType = Literal[
    "scream",
    "laughter",
    "excitement",
    "rapid_speech",
    "whisper_tension",
    "game_impact",
    "game_action_burst",
    "sudden_silence_tension",
    "group_reaction",
]

TrackAnalysisMode = Literal["voice", "game", "mixed"]


class VocalBaseline(BaseModel):
    """Robust per-speaker vocal baseline computed via median and MAD on speech intervals."""

    audio_track_index: int = Field(ge=1)
    speaker_label: str = "SPEAKER"
    voiced_windows: int = Field(default=0, ge=0)
    speech_windows: int = Field(default=0, ge=0)
    median_pitch_hz: float | None = None
    mad_pitch_hz: float | None = None
    p90_pitch_hz: float | None = None
    median_rms_dbfs: float = -60.0
    mad_rms_dbfs: float = 3.0
    median_speech_rate_wps: float = 0.0
    mad_speech_rate_wps: float = 0.5
    valid: bool = False


class AudioTimelinePoint(BaseModel):
    """Uniformly sampled acoustic & emotional-intensity features on the source timeline."""

    time_seconds: float = Field(ge=0.0)
    rms_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    pitch_hz: float | None = None
    pitch_semitones_vs_baseline: float | None = None
    energy_z_score: float = 0.0
    speech_rate_wps: float = 0.0
    spectral_centroid_hz: float = 0.0
    low_band_ratio: float = 0.0
    onset_flux: float = 0.0
    laughter_mod_score: float = 0.0
    emotional_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    is_speech: bool = False


class AcousticEvent(BaseModel):
    """Detected acoustic/emotional highlight or tension event with confidence score."""

    event_id: str = ""
    track_index: int = Field(ge=1)
    track_role: str = "unclassified"
    speaker_label: str = "SPEAKER"
    event_type: AudioEventType
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    peak_seconds: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    intensity: float = Field(ge=0.0, le=1.0)
    peak_rms_dbfs: float = -120.0
    peak_pitch_hz: float | None = None
    pitch_semitones_vs_baseline: float | None = None
    reason: str = ""

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class TrackAudioIntelligence(BaseModel):
    """Complete Phase 3 acoustic analysis output for one non-silent, non-redundant audio track."""

    audio_track_index: int = Field(ge=1)
    track_role: str = "unclassified"
    speaker_label: str = "SPEAKER"
    analysis_mode: TrackAnalysisMode = "mixed"
    source_wav_path: str
    duration_seconds: float = Field(ge=0.0)
    vocal_baseline: VocalBaseline | None = None
    timeline_step_seconds: float = 0.5
    timeline: list[AudioTimelinePoint] = Field(default_factory=list)
    events: list[AcousticEvent] = Field(default_factory=list)
    mean_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    elapsed_seconds: float = 0.0


class CombinedIntensityPoint(BaseModel):
    """Fused cross-track audio intensity timeline point (voice + game) for Phase 5 fusion."""

    time_seconds: float = Field(ge=0.0)
    voice_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    game_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    combined_intensity: float = Field(default=0.0, ge=0.0, le=1.0)


class AudioIntelligenceManifest(BaseModel):
    """Cached, standardized Phase 3 acoustic event & intensity manifest."""

    schema_version: str = "3.0.0"
    media_id: str
    created_at: str
    source_path: str
    timeline_step_seconds: float = 0.5
    analyzed_track_indices: list[int] = Field(default_factory=list)
    tracks: list[TrackAudioIntelligence] = Field(default_factory=list)
    merged_events: list[AcousticEvent] = Field(default_factory=list)
    combined_intensity_timeline: list[CombinedIntensityPoint] = Field(default_factory=list)
    total_events: int = 0
    elapsed_seconds: float = 0.0
    cache_dir: str
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)
