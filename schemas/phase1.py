"""Phase 1 schemas for exact rational timestamps, FFprobe metadata, VFR, and multi-track audio."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, Field

AudioTrackRole = Literal[
    "mic",
    "discord_voice",
    "game_audio",
    "full_mix",
    "music",
    "silent_unused",
    "unclassified",
]


class RationalTime(BaseModel):
    """Exact rational timestamp in seconds (numerator / denominator) to prevent float drift."""

    numerator: int
    denominator: int = Field(gt=0)

    def as_fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    @property
    def seconds(self) -> float:
        return self.numerator / self.denominator

    @classmethod
    def from_fraction(cls, value: Fraction) -> "RationalTime":
        return cls(numerator=value.numerator, denominator=value.denominator)

    @classmethod
    def from_frame(cls, frame_index: int, fps_num: int, fps_den: int = 1) -> "RationalTime":
        """Convert a 0-based frame index at exact rational FPS (`fps_num/fps_den`) to seconds."""
        if fps_num <= 0 or fps_den <= 0:
            raise ValueError("FPS rational numerator and denominator must be positive.")
        frac = Fraction(frame_index * fps_den, fps_num)
        return cls.from_fraction(frac)

    def to_frame(self, fps_num: int, fps_den: int = 1) -> int:
        """Convert this rational timestamp to the nearest exact integer frame index."""
        if fps_num <= 0 or fps_den <= 0:
            raise ValueError("FPS rational numerator and denominator must be positive.")
        exact_frames = self.as_fraction() * Fraction(fps_num, fps_den)
        return int(round(exact_frames))


class MediaFingerprint(BaseModel):
    """Deterministic identity for caching and non-destructive integrity checks."""

    media_id: str
    hash_mode: Literal["full_sha256", "sampled_sha256"]
    size_bytes: int = Field(ge=0)
    mtime_ns: int
    digest: str


class VfrAnalysis(BaseModel):
    """Results of two-tier (header + packet PTS delta) VFR detection."""

    is_vfr: bool = False
    header_mismatch: bool = False
    packet_jitter_detected: bool = False
    r_frame_rate: str = "0/1"
    avg_frame_rate: str = "0/1"
    nominal_fps: float = 0.0
    avg_fps: float = 0.0
    sampled_packets: int = 0
    min_delta_ms: float | None = None
    max_delta_ms: float | None = None
    median_delta_ms: float | None = None
    jitter_pct: float | None = None
    reason: str = "Constant frame rate detected."


class VfrConformResult(BaseModel):
    """Outcome of optional non-destructive CFR conform into workspace cache."""

    vfr_detected: bool = False
    policy: Literal["warn", "conform"] = "warn"
    action_taken: Literal["none", "warn_only", "conformed_cfr"] = "none"
    target_fps: float | None = None
    conformed_video_path: str | None = None
    warning: str | None = None


class VideoStreamMetadata(BaseModel):
    """Standardized FFprobe metadata for the primary video stream."""

    stream_index: int
    codec_name: str = ""
    codec_long_name: str = ""
    profile: str = ""
    width: int = 0
    height: int = 0
    pix_fmt: str = ""
    r_frame_rate: str = "0/1"
    avg_frame_rate: str = "0/1"
    fps_num: int = 30
    fps_den: int = 1
    nominal_fps: float = 30.0
    time_base: str = "1/1000"
    start_time_seconds: float = 0.0
    start_timecode: str = "00:00:00:00"
    duration_seconds: float = 0.0
    duration_rational: RationalTime = Field(
        default_factory=lambda: RationalTime(numerator=0, denominator=1)
    )
    frame_count: int = 0
    bit_rate: int | None = None


class AudioStreamMetadata(BaseModel):
    """Standardized FFprobe metadata for a single embedded audio stream."""

    stream_index: int
    audio_track_index: int = Field(ge=1)
    codec_name: str = ""
    channels: int = Field(default=0, ge=0)
    channel_layout: str = ""
    sample_rate: int = Field(default=0, ge=0)
    bit_rate: int | None = None
    start_time_seconds: float = 0.0
    duration_seconds: float = 0.0
    language: str = ""
    title: str = ""


class ExtractedAudioTrack(BaseModel):
    """Analysis-ready extracted audio track with acoustic summary & inferred/overridden role."""

    audio_track_index: int = Field(ge=1)
    stream_index: int
    title: str = ""
    channels_source: int = Field(default=0, ge=0)
    sample_rate_source: int = Field(default=0, ge=0)
    analysis_wav_path: str
    analysis_sample_rate: int = 16000
    duration_seconds: float = 0.0
    rms_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    silence_ratio: float = 1.0
    speech_band_ratio: float = 0.0
    dynamic_burstiness: float = 0.0
    role: AudioTrackRole = "unclassified"
    role_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    role_reason: str = ""
    is_redundant_mix: bool = False
    correlated_with_tracks: list[int] = Field(default_factory=list)
    enabled_for_transcription: bool = False
    enabled_for_timeline: bool = True
    user_overridden: bool = False


class MediaAssetManifest(BaseModel):
    """Cached, standardized Phase 1 preprocessing manifest for a single raw recording."""

    schema_version: str = "1.0.0"
    media_id: str
    created_at: str
    source_path: str
    working_video_path: str
    fingerprint: MediaFingerprint
    container_format: str = ""
    duration_seconds: float = 0.0
    size_bytes: int = 0
    bit_rate: int | None = None
    video_stream: VideoStreamMetadata
    audio_streams: list[AudioStreamMetadata] = Field(default_factory=list)
    extracted_audio_tracks: list[ExtractedAudioTrack] = Field(default_factory=list)
    vfr_analysis: VfrAnalysis = Field(default_factory=VfrAnalysis)
    vfr_conform: VfrConformResult = Field(default_factory=VfrConformResult)
    cache_dir: str
    cache_hit: bool = False
    source_untouched: bool = True
    warnings: list[str] = Field(default_factory=list)
