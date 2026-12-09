"""Offline unit tests for Phase 2 VAD interval logic, resource selection, multi-track merge, and caching."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.transcript_analyst.pipeline import (
    load_cached_transcript,
    merge_track_segments,
    save_transcript_manifest,
)
from agents.transcript_analyst.transcriber import role_to_speaker_label
from agents.transcript_analyst.vad import (
    build_vad_summary,
    derive_silence_intervals,
    normalize_speech_intervals,
)
from core.resource_manager import GpuSnapshot, select_whisper_compute
from main import parse_track_indices_arg
from schemas.phase2 import (
    SpeechInterval,
    TrackTranscript,
    TranscriptManifest,
    TranscriptSegment,
    TranscriptWord,
    VadSummary,
)


@pytest.mark.unit
def test_vad_speech_normalization_and_silence_inversion() -> None:
    raw = [
        SpeechInterval(start_seconds=5.0, end_seconds=8.0),
        SpeechInterval(start_seconds=1.0, end_seconds=3.0),
        SpeechInterval(start_seconds=2.8, end_seconds=4.0),  # overlaps 1..3
    ]
    norm = normalize_speech_intervals(raw, total_duration_seconds=10.0)
    assert len(norm) == 2
    assert (norm[0].start_seconds, norm[0].end_seconds) == (1.0, 4.0)
    assert (norm[1].start_seconds, norm[1].end_seconds) == (5.0, 8.0)

    silences = derive_silence_intervals(norm, total_duration_seconds=10.0, min_silence_seconds=0.5)
    assert [(s.start_seconds, s.end_seconds) for s in silences] == [
        (0.0, 1.0),
        (4.0, 5.0),
        (8.0, 10.0),
    ]

    summary = build_vad_summary(2, norm, total_duration_seconds=10.0, min_silence_seconds=0.5)
    assert summary.speech_seconds == 6.0
    assert summary.silence_seconds == 4.0
    assert summary.speech_ratio == 0.6


@pytest.mark.unit
def test_vad_all_silence_track() -> None:
    summary = build_vad_summary(1, [], total_duration_seconds=12.5, min_silence_seconds=0.5)
    assert summary.speech_seconds == 0.0
    assert summary.silence_seconds == 12.5
    assert len(summary.silence_intervals) == 1
    assert summary.silence_intervals[0].end_seconds == 12.5


@pytest.mark.unit
def test_select_whisper_compute_gpu_and_cpu_fallback() -> None:
    healthy_gpu = GpuSnapshot(
        available=True,
        name="RTX 3050 6GB",
        total_vram_mb=6144,
        free_vram_mb=5200,
        resolve_running=False,
    )
    sel_auto = select_whisper_compute(
        requested_device="auto", gpu_snapshot=healthy_gpu, ct2_cuda_ready=True
    )
    assert sel_auto.resolved_device == "cuda"
    assert sel_auto.compute_type == "float16"

    # Low VRAM while Resolve is open -> auto falls back cleanly to CPU int8 + warns
    tight_gpu = GpuSnapshot(
        available=True,
        name="RTX 3050 6GB",
        total_vram_mb=6144,
        free_vram_mb=900,
        resolve_running=True,
    )
    sel_fallback = select_whisper_compute(
        requested_device="auto",
        min_cuda_free_vram_mb=1800,
        gpu_snapshot=tight_gpu,
        ct2_cuda_ready=True,
    )
    assert sel_fallback.resolved_device == "cpu"
    assert sel_fallback.compute_type == "int8"
    assert any("Resolve" in w for w in sel_fallback.warnings)

    # Explicit CUDA with low VRAM -> uses int8_float16
    sel_cuda_tight = select_whisper_compute(
        requested_device="cuda",
        min_cuda_free_vram_mb=1800,
        gpu_snapshot=tight_gpu,
        ct2_cuda_ready=True,
    )
    assert sel_cuda_tight.resolved_device == "cuda"
    assert sel_cuda_tight.compute_type == "int8_float16"

    # Explicit CUDA when runtime missing -> automatic CPU fallback
    sel_no_cuda = select_whisper_compute(
        requested_device="cuda", gpu_snapshot=healthy_gpu, ct2_cuda_ready=False
    )
    assert sel_no_cuda.resolved_device == "cpu"
    assert sel_no_cuda.compute_type == "int8"


@pytest.mark.unit
def test_merge_track_segments_chronological_multitrack() -> None:
    vad_stub = VadSummary(
        audio_track_index=1, total_duration_seconds=20.0, speech_seconds=5.0, silence_seconds=15.0, speech_ratio=0.25
    )
    t_mic = TrackTranscript(
        audio_track_index=2,
        track_role="mic",
        speaker_label="HOST",
        source_wav_path="mic.wav",
        duration_seconds=20.0,
        vad=vad_stub,
        segments=[
            TranscriptSegment(
                track_index=2,
                track_role="mic",
                speaker_label="HOST",
                start=1.0,
                end=3.0,
                text="Watch left!",
                words=[TranscriptWord(word="Watch", start=1.0, end=1.5, probability=0.95)],
            ),
            TranscriptSegment(
                track_index=2,
                track_role="mic",
                speaker_label="HOST",
                start=8.0,
                end=10.0,
                text="Nice clutch!",
            ),
        ],
    )
    t_discord = TrackTranscript(
        audio_track_index=3,
        track_role="discord_voice",
        speaker_label="TEAMMATE",
        source_wav_path="discord.wav",
        duration_seconds=20.0,
        vad=vad_stub,
        segments=[
            TranscriptSegment(
                track_index=3,
                track_role="discord_voice",
                speaker_label="TEAMMATE",
                start=4.0,
                end=6.0,
                text="Got him!",
            )
        ],
    )

    merged = merge_track_segments([t_mic, t_discord])
    assert [s.segment_id for s in merged] == ["S0001", "S0002", "S0003"]
    assert [s.speaker_label for s in merged] == ["HOST", "TEAMMATE", "HOST"]
    assert [s.text for s in merged] == ["Watch left!", "Got him!", "Nice clutch!"]


@pytest.mark.unit
def test_transcript_cache_hit_and_invalidation(tmp_path: Path) -> None:
    manifest = TranscriptManifest(
        media_id="abc123_100",
        created_at="2026-12-09T00:00:00Z",
        source_path="sample.mp4",
        model_size="small",
        compute_type="float16",
        requested_device="auto",
        resolved_device="cuda",
        language_mode="auto",
        vad_enabled=True,
        transcribed_track_indices=[2, 3],
        cache_dir=str(tmp_path),
    )
    save_transcript_manifest(manifest)

    hit = load_cached_transcript(
        media_cache_dir=tmp_path,
        expected_media_id="abc123_100",
        expected_model_size="small",
        expected_language_mode="auto",
        expected_vad_enabled=True,
        expected_track_indices=[3, 2],
    )
    assert hit is not None
    assert hit.cache_hit is True

    # Model size change invalidates cache
    assert (
        load_cached_transcript(tmp_path, "abc123_100", "medium", "auto", True, [2, 3])
        is None
    )
    # Track list change invalidates cache
    assert (
        load_cached_transcript(tmp_path, "abc123_100", "small", "auto", True, [2])
        is None
    )


@pytest.mark.unit
def test_speaker_labels_and_track_indices_parser() -> None:
    assert role_to_speaker_label("mic", 2) == "HOST"
    assert role_to_speaker_label("discord_voice", 3) == "TEAMMATE"
    assert role_to_speaker_label("game_audio", 1) == "GAME_AUDIO"
    assert parse_track_indices_arg("3, 2, 2") == [2, 3]
    with pytest.raises(ValueError):
        parse_track_indices_arg("0,2")
