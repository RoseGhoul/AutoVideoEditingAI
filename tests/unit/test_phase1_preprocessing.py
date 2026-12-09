"""Unit tests for Phase 1 rational timestamps, FFprobe parsing, VFR detection, caching, and audio classification."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from integrations.ffmpeg.probe import (
    FfmpegError,
    evaluate_vfr_metrics,
    parse_ffprobe_payload,
    parse_rational_rate,
)
from integrations.ffmpeg.vfr_conform import choose_standard_cfr_fps
from main import parse_track_roles_arg
from preprocessing.audio_classifier import classify_extracted_tracks
from preprocessing.media_cache import (
    compute_media_fingerprint,
    load_cached_manifest,
    save_manifest,
)
from schemas.phase1 import (
    AudioStreamMetadata,
    MediaAssetManifest,
    RationalTime,
    VfrConformResult,
    VideoStreamMetadata,
)


def _write_mono_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


@pytest.mark.unit
def test_rational_time_exact_frame_roundtrip() -> None:
    # Verify zero cumulative float drift even at 3 hours of 59.94 fps (60000/1001)
    frame_idx = 647_352
    rt = RationalTime.from_frame(frame_idx, 60000, 1001)
    assert rt.to_frame(60000, 1001) == frame_idx

    # Exact 60 fps
    rt60 = RationalTime.from_frame(180, 60, 1)
    assert rt60.seconds == 3.0
    assert rt60.to_frame(60, 1) == 180


@pytest.mark.unit
def test_parse_rational_rate() -> None:
    assert parse_rational_rate("60000/1001") == (60000, 1001)
    assert parse_rational_rate("60/1") == (60, 1)
    assert parse_rational_rate("0/0") == (0, 1)
    assert parse_rational_rate(None) == (0, 1)


@pytest.mark.unit
def test_parse_ffprobe_payload_multitrack() -> None:
    payload = {
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "duration": "53.300000",
            "size": "68538644",
            "bit_rate": "10287226",
            "tags": {"timecode": "01:00:00:00"},
        },
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "hevc",
                "width": 1920,
                "height": 1080,
                "pix_fmt": "yuv420p",
                "r_frame_rate": "60/1",
                "avg_frame_rate": "60/1",
                "time_base": "1/15360",
                "duration": "53.300000",
                "nb_frames": "3198",
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "channel_layout": "stereo",
                "sample_rate": "48000",
                "tags": {"title": "Track1"},
            },
            {
                "index": 2,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "channel_layout": "stereo",
                "sample_rate": "48000",
                "tags": {"title": "Mic"},
            },
        ],
    }
    container, video, audios = parse_ffprobe_payload(payload)
    assert container["size_bytes"] == 68538644
    assert video.width == 1920 and video.height == 1080
    assert video.fps_num == 60 and video.fps_den == 1
    assert video.frame_count == 3198
    assert video.start_timecode == "01:00:00:00"
    assert len(audios) == 2
    assert audios[0].audio_track_index == 1
    assert audios[1].audio_track_index == 2
    assert audios[1].title == "Mic"

    with pytest.raises(FfmpegError):
        parse_ffprobe_payload({"format": {}, "streams": []})


@pytest.mark.unit
def test_evaluate_vfr_metrics_cfr_vs_vfr() -> None:
    # Clean 60 FPS CFR
    pts_cfr = [i / 60.0 for i in range(300)]
    cfr = evaluate_vfr_metrics("60/1", "60/1", pts_cfr)
    assert cfr.is_vfr is False
    assert cfr.header_mismatch is False
    assert cfr.packet_jitter_detected is False

    # Header mismatch VFR
    vfr_hdr = evaluate_vfr_metrics("1000/1", "58.2", pts_cfr)
    assert vfr_hdr.is_vfr is True
    assert vfr_hdr.header_mismatch is True

    # Hidden packet PTS jitter even when headers claim 60/1
    pts_vfr = [0.0]
    for i in range(1, 200):
        step = (1.0 / 60.0) if (i % 4 != 0) else (1.0 / 24.0)
        pts_vfr.append(pts_vfr[-1] + step)
    vfr_pkt = evaluate_vfr_metrics("60/1", "60/1", pts_vfr)
    assert vfr_pkt.is_vfr is True
    assert vfr_pkt.packet_jitter_detected is True


@pytest.mark.unit
def test_choose_standard_cfr_fps() -> None:
    assert choose_standard_cfr_fps(59.6) == 59.94
    assert choose_standard_cfr_fps(60.1) == 60.0
    assert choose_standard_cfr_fps(29.85) == 29.97


@pytest.mark.unit
def test_multitrack_audio_classifier_detects_full_mix_mic_game_and_silent(tmp_path: Path) -> None:
    sr = 16000
    duration_s = 12
    t = np.linspace(0, duration_s, sr * duration_s, endpoint=False, dtype=np.float32)

    # Track 2: Bursty voice-band signal (800 Hz + 1400 Hz) active on alternating seconds
    mic_gate = ((t % 2.0) < 0.7).astype(np.float32)
    mic = mic_gate * (0.25 * np.sin(2 * np.pi * 800 * t) + 0.15 * np.sin(2 * np.pi * 1400 * t))

    # Track 3: Continuous broadband game bed (low bass 100 Hz + high 5000 Hz + subtle swells)
    game_env = 0.15 + 0.10 * np.sin(2 * np.pi * 0.35 * t)
    game = game_env * (
        0.6 * np.sin(2 * np.pi * 100 * t)
        + 0.4 * np.sin(2 * np.pi * 5200 * t)
        + 0.1 * np.sin(2 * np.pi * 1000 * t)
    )

    # Track 1: Composite OBS Full Mix = Mic + Game
    full_mix = 0.7 * mic + 0.7 * game

    # Track 4: Silent unused OBS track
    silent = np.zeros_like(t)

    wavs = {
        1: _write_mono_wav(tmp_path / "t1.wav", full_mix, sr),
        2: _write_mono_wav(tmp_path / "t2.wav", mic, sr),
        3: _write_mono_wav(tmp_path / "t3.wav", game, sr),
        4: _write_mono_wav(tmp_path / "t4.wav", silent, sr),
    }
    streams = [
        AudioStreamMetadata(stream_index=i, audio_track_index=i, channels=2, sample_rate=48000)
        for i in (1, 2, 3, 4)
    ]

    classified = classify_extracted_tracks(streams, wavs, chunk_seconds=5)
    by_idx = {c.audio_track_index: c for c in classified}

    assert by_idx[1].role == "full_mix"
    assert by_idx[1].is_redundant_mix is True
    assert by_idx[1].enabled_for_transcription is False
    assert by_idx[1].enabled_for_timeline is False

    assert by_idx[2].role == "mic"
    assert by_idx[2].enabled_for_transcription is True
    assert by_idx[2].enabled_for_timeline is True

    assert by_idx[3].role == "game_audio"
    assert by_idx[3].enabled_for_transcription is False
    assert by_idx[3].enabled_for_timeline is True

    assert by_idx[4].role == "silent_unused"
    assert by_idx[4].enabled_for_transcription is False
    assert by_idx[4].enabled_for_timeline is False

    # Verify explicit user overrides always win
    overridden = classify_extracted_tracks(
        streams, wavs, chunk_seconds=5, track_role_overrides={3: "discord_voice"}
    )
    by_idx_ov = {c.audio_track_index: c for c in overridden}
    assert by_idx_ov[3].role == "discord_voice"
    assert by_idx_ov[3].user_overridden is True
    assert by_idx_ov[3].enabled_for_transcription is True


@pytest.mark.unit
def test_duplicate_active_tracks_deduplicated(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 6, sr * 6, endpoint=False, dtype=np.float32)
    env = (0.15 + 0.12 * np.sin(2 * np.pi * 0.5 * t)).astype(np.float32)
    sig = env * (0.6 * np.sin(2 * np.pi * 120 * t) + 0.4 * np.sin(2 * np.pi * 4500 * t))
    silent = np.zeros_like(t)

    wavs = {
        1: _write_mono_wav(tmp_path / "d1.wav", silent, sr),
        2: _write_mono_wav(tmp_path / "d2.wav", sig, sr),
        3: _write_mono_wav(tmp_path / "d3.wav", sig, sr),
    }
    streams = [
        AudioStreamMetadata(stream_index=i, audio_track_index=i, channels=2, sample_rate=48000)
        for i in (1, 2, 3)
    ]
    classified = classify_extracted_tracks(streams, wavs, chunk_seconds=3)
    by_idx = {c.audio_track_index: c for c in classified}

    assert by_idx[1].role == "silent_unused"
    assert by_idx[2].is_redundant_mix is False
    assert by_idx[2].enabled_for_timeline is True
    assert by_idx[3].role == "full_mix"
    assert by_idx[3].is_redundant_mix is True
    assert by_idx[3].enabled_for_transcription is False
    assert by_idx[3].enabled_for_timeline is False


@pytest.mark.unit
def test_single_track_fallback_enables_transcription(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 4, sr * 4, endpoint=False, dtype=np.float32)
    mixed = 0.2 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.sin(2 * np.pi * 4800 * t)
    wavs = {1: _write_mono_wav(tmp_path / "single.wav", mixed, sr)}
    streams = [AudioStreamMetadata(stream_index=1, audio_track_index=1, channels=2, sample_rate=48000)]

    classified = classify_extracted_tracks(streams, wavs, chunk_seconds=4)
    assert len(classified) == 1
    assert classified[0].enabled_for_transcription is True


@pytest.mark.unit
def test_fingerprint_and_cache_hit_and_invalidation(tmp_path: Path) -> None:
    video = tmp_path / "vid.mp4"
    video.write_bytes(b"fake-video-content" * 1024)
    fp = compute_media_fingerprint(video, full_hash_max_mb=10)
    assert fp.hash_mode == "full_sha256"

    cache_root = tmp_path / "cache"
    cache_dir = cache_root / fp.media_id
    manifest = MediaAssetManifest(
        media_id=fp.media_id,
        created_at="2026-12-09T00:00:00Z",
        source_path=str(video),
        working_video_path=str(video),
        fingerprint=fp,
        video_stream=VideoStreamMetadata(stream_index=0),
        vfr_conform=VfrConformResult(policy="warn"),
        cache_dir=str(cache_dir),
    )
    save_manifest(manifest)

    hit = load_cached_manifest(cache_root, fp, expected_vfr_policy="warn")
    assert hit is not None
    assert hit.cache_hit is True

    # Policy change invalidates cache
    miss = load_cached_manifest(cache_root, fp, expected_vfr_policy="conform")
    assert miss is None


@pytest.mark.unit
def test_parse_track_roles_arg() -> None:
    assert parse_track_roles_arg("1:full_mix, 2:mic, 3:game_audio") == {
        1: "full_mix",
        2: "mic",
        3: "game_audio",
    }
    with pytest.raises(ValueError):
        parse_track_roles_arg("1:invalid_role")
    with pytest.raises(ValueError):
        parse_track_roles_arg("0:mic")
