"""Phase 2 schemas for Silero VAD intervals, word-level transcripts, and hardware benchmarks."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SpeechInterval(BaseModel):
    """Contiguous voice-active interval in seconds on the source timeline."""

    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class SilenceInterval(BaseModel):
    """Contiguous non-speech/silence interval in seconds on the source timeline."""

    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class VadSummary(BaseModel):
    """Voice Activity Detection results for a single audio track."""

    audio_track_index: int = Field(ge=1)
    total_duration_seconds: float = Field(ge=0.0)
    speech_seconds: float = Field(ge=0.0)
    silence_seconds: float = Field(ge=0.0)
    speech_ratio: float = Field(ge=0.0, le=1.0)
    speech_intervals: list[SpeechInterval] = Field(default_factory=list)
    silence_intervals: list[SilenceInterval] = Field(default_factory=list)


class TranscriptWord(BaseModel):
    """Word-level timestamped token emitted by faster-whisper."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    probability: float = Field(default=0.0, ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    """Timestamped speech segment with speaker/track attribution and word-level timing."""

    segment_id: str = ""
    track_index: int = Field(ge=1)
    track_role: str = "unclassified"
    speaker_label: str = "SPEAKER"
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[TranscriptWord] = Field(default_factory=list)
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 0.0
    language: str = ""


class TranscriptPassResult(BaseModel):
    """Single Whisper decoding pass result stored for 3-pass consensus verification."""

    pass_index: int = Field(ge=1)
    pass_name: str
    task: str = "translate"
    language: str = "auto"
    beam_size: int = 5
    temperature: float = 0.0
    detected_language: str = ""
    language_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    word_count: int = 0
    elapsed_seconds: float = 0.0


class TrackTranscript(BaseModel):
    """Complete VAD + Whisper transcription output for one extracted audio track."""

    audio_track_index: int = Field(ge=1)
    track_role: str = "unclassified"
    speaker_label: str = "SPEAKER"
    source_wav_path: str
    duration_seconds: float = Field(ge=0.0)
    detected_language: str = ""
    language_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    vad: VadSummary
    segments: list[TranscriptSegment] = Field(default_factory=list)
    extraction_passes: list[TranscriptPassResult] = Field(default_factory=list)
    word_count: int = 0
    elapsed_seconds: float = 0.0
    realtime_factor: float = 0.0


class TranscriptManifest(BaseModel):
    """Cached, standardized Phase 2 transcript manifest across all transcribed audio tracks."""

    schema_version: str = "2.1.0"
    media_id: str
    created_at: str
    source_path: str
    model_size: str
    compute_type: str
    requested_device: str
    resolved_device: str
    device_reason: str = ""
    task: str = "translate"
    language_mode: str = "auto"
    extraction_passes_count: int = Field(default=1, ge=1, le=5)
    multipass_reconciled: bool = False
    game_context_pack: str = "generic_gaming"
    vad_enabled: bool = True
    transcribed_track_indices: list[int] = Field(default_factory=list)
    tracks: list[TrackTranscript] = Field(default_factory=list)
    merged_segments: list[TranscriptSegment] = Field(default_factory=list)
    total_words: int = 0
    total_speech_seconds: float = 0.0
    total_elapsed_seconds: float = 0.0
    cache_dir: str
    cache_hit: bool = False
    warnings: list[str] = Field(default_factory=list)


class WhisperBenchmarkEntry(BaseModel):
    """Single hardware benchmark measurement for a (model, device, compute_type) combination."""

    model_size: str
    requested_device: str
    resolved_device: str
    compute_type: str
    audio_duration_seconds: float
    load_seconds: float
    transcribe_seconds: float
    total_seconds: float
    speedup_vs_realtime: float
    segments_found: int
    words_found: int
    vram_before_mb: int | None = None
    vram_after_mb: int | None = None
    success: bool = True
    error: str | None = None


class WhisperBenchmarkReport(BaseModel):
    """Collection of hardware benchmark measurements on the local machine."""

    created_at: str
    sample_wav_path: str
    audio_duration_seconds: float
    gpu_name: str | None = None
    results: list[WhisperBenchmarkEntry] = Field(default_factory=list)
