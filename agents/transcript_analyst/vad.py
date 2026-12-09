"""Silero VAD ONNX wrapper and deterministic speech/silence timeline derivation."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from schemas.phase2 import SilenceInterval, SpeechInterval, VadSummary


def load_mono_float32_wav(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a 16-bit PCM WAV as normalized float32 mono samples without extra dependencies."""
    resolved = wav_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"WAV file not found: {resolved}")

    with wave.open(str(resolved), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {resolved}")
        raw = wf.readframes(n_frames)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, sample_rate


def normalize_speech_intervals(
    intervals: list[SpeechInterval],
    total_duration_seconds: float,
) -> list[SpeechInterval]:
    """Clamp, sort, and merge overlapping speech intervals."""
    if not intervals or total_duration_seconds <= 0:
        return []
    clamped = [
        SpeechInterval(
            start_seconds=round(max(0.0, min(iv.start_seconds, total_duration_seconds)), 4),
            end_seconds=round(max(0.0, min(iv.end_seconds, total_duration_seconds)), 4),
        )
        for iv in intervals
        if iv.end_seconds > iv.start_seconds
    ]
    if not clamped:
        return []
    clamped.sort(key=lambda iv: (iv.start_seconds, iv.end_seconds))

    merged: list[SpeechInterval] = [clamped[0]]
    for current in clamped[1:]:
        prev = merged[-1]
        if current.start_seconds <= prev.end_seconds + 1e-4:
            merged[-1] = SpeechInterval(
                start_seconds=prev.start_seconds,
                end_seconds=max(prev.end_seconds, current.end_seconds),
            )
        else:
            merged.append(current)
    return merged


def derive_silence_intervals(
    speech_intervals: list[SpeechInterval],
    total_duration_seconds: float,
    min_silence_seconds: float = 0.25,
) -> list[SilenceInterval]:
    """Invert normalized speech intervals to compute contiguous silence gaps."""
    if total_duration_seconds <= 0:
        return []
    normalized = normalize_speech_intervals(speech_intervals, total_duration_seconds)
    if not normalized:
        if total_duration_seconds >= min_silence_seconds:
            return [
                SilenceInterval(
                    start_seconds=0.0,
                    end_seconds=round(total_duration_seconds, 4),
                )
            ]
        return []

    silences: list[SilenceInterval] = []
    cursor = 0.0
    for iv in normalized:
        gap = iv.start_seconds - cursor
        if gap >= min_silence_seconds:
            silences.append(
                SilenceInterval(
                    start_seconds=round(cursor, 4),
                    end_seconds=round(iv.start_seconds, 4),
                )
            )
        cursor = max(cursor, iv.end_seconds)

    trailing = total_duration_seconds - cursor
    if trailing >= min_silence_seconds:
        silences.append(
            SilenceInterval(
                start_seconds=round(cursor, 4),
                end_seconds=round(total_duration_seconds, 4),
            )
        )
    return silences


def build_vad_summary(
    audio_track_index: int,
    speech_intervals: list[SpeechInterval],
    total_duration_seconds: float,
    min_silence_seconds: float = 0.25,
) -> VadSummary:
    """Assemble a validated `VadSummary` from speech intervals and total track duration."""
    normalized = normalize_speech_intervals(speech_intervals, total_duration_seconds)
    silences = derive_silence_intervals(
        normalized, total_duration_seconds, min_silence_seconds=min_silence_seconds
    )
    speech_sec = round(sum(iv.duration_seconds for iv in normalized), 4)
    silence_sec = round(max(0.0, total_duration_seconds - speech_sec), 4)
    ratio = round(min(1.0, speech_sec / total_duration_seconds), 4) if total_duration_seconds > 0 else 0.0
    return VadSummary(
        audio_track_index=audio_track_index,
        total_duration_seconds=round(total_duration_seconds, 4),
        speech_seconds=speech_sec,
        silence_seconds=silence_sec,
        speech_ratio=ratio,
        speech_intervals=normalized,
        silence_intervals=silences,
    )


def run_silero_vad_samples(
    samples: np.ndarray,
    sample_rate: int,
    audio_track_index: int,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 500,
    speech_pad_ms: int = 200,
) -> VadSummary:
    """Run Silero VAD ONNX directly on pre-loaded mono float32 audio samples."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    total_duration = (samples.size / sample_rate) if sample_rate > 0 else 0.0
    if samples.size == 0 or sample_rate <= 0:
        return build_vad_summary(audio_track_index, [], 0.0)

    vad_options = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )
    raw_chunks = get_speech_timestamps(
        audio=samples,
        vad_options=vad_options,
        sampling_rate=sample_rate,
    )

    speech_intervals = [
        SpeechInterval(
            start_seconds=round(float(chunk["start"]) / sample_rate, 4),
            end_seconds=round(float(chunk["end"]) / sample_rate, 4),
        )
        for chunk in raw_chunks
        if float(chunk["end"]) > float(chunk["start"])
    ]
    return build_vad_summary(
        audio_track_index=audio_track_index,
        speech_intervals=speech_intervals,
        total_duration_seconds=total_duration,
        min_silence_seconds=min_silence_duration_ms / 1000.0,
    )


def run_silero_vad(
    wav_path: Path,
    audio_track_index: int,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 500,
    speech_pad_ms: int = 200,
) -> VadSummary:
    """Run Silero VAD ONNX (bundled with faster-whisper) on a 16 kHz mono WAV track."""
    samples, sample_rate = load_mono_float32_wav(wav_path)
    return run_silero_vad_samples(
        samples=samples,
        sample_rate=sample_rate,
        audio_track_index=audio_track_index,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )
