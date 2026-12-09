"""Windowed acoustic feature extraction (energy, spectrum, onset flux, laughter modulation, speech rate)."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import stft

from agents.audio_analyst.pitch import estimate_pitch_track_vad_gated
from core.config import AudioAnalysisConfig
from schemas.phase2 import SpeechInterval, TranscriptWord
from schemas.phase3 import AudioTimelinePoint, TrackAnalysisMode


def _dbfs(linear_amp: float) -> float:
    if linear_amp <= 1e-6:
        return -120.0
    return round(20.0 * math.log10(linear_amp), 2)


def _compute_laughter_modulation_score(
    env_50hz: np.ndarray,
    center_idx: int,
    env_rate_hz: float = 50.0,
    window_sec: float = 1.6,
) -> float:
    """Measure rhythmic 3.5-8.0 Hz syllabic amplitude modulation characteristic of laughter."""
    half = int(round(0.5 * window_sec * env_rate_hz))
    start = max(0, center_idx - half)
    end = min(env_50hz.size, center_idx + half)
    seg = env_50hz[start:end]
    if seg.size < 24:
        return 0.0

    seg = seg.astype(np.float64)
    mean_val = float(np.mean(seg))
    if mean_val < 0.012:
        return 0.0

    centered = seg - mean_val
    mod_depth = float(np.std(centered) / (mean_val + 1e-9))
    if mod_depth < 0.25:
        return 0.0

    window = np.hanning(seg.size)
    power = np.abs(np.fft.rfft(centered * window)) ** 2
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / env_rate_hz)

    valid_mask = (freqs >= 1.0) & (freqs <= 15.0)
    total_power = float(np.sum(power[valid_mask]))
    if total_power <= 1e-12:
        return 0.0

    laugh_mask = (freqs >= 3.5) & (freqs <= 8.0)
    band_ratio = float(np.sum(power[laugh_mask]) / total_power)
    depth_factor = min(1.0, mod_depth / 0.65)
    return round(min(1.0, band_ratio * depth_factor), 4)


def extract_windowed_features(
    samples: np.ndarray,
    sample_rate: int,
    cfg: AudioAnalysisConfig,
    analysis_mode: TrackAnalysisMode,
    speech_intervals: list[SpeechInterval] | None = None,
    words: list[TranscriptWord] | None = None,
    step_seconds: float | None = None,
) -> list[AudioTimelinePoint]:
    """Extract aligned acoustic features at uniform `step_seconds` intervals."""
    step = step_seconds or cfg.timeline_step_seconds
    total_duration = (samples.size / sample_rate) if sample_rate > 0 else 0.0
    if samples.size == 0 or total_duration <= 0:
        return []

    step_samples = max(1, int(round(step * sample_rate)))
    n_windows = max(1, int(math.ceil(samples.size / step_samples)))

    # 1. Chunked STFT (5-minute blocks) so multi-hour VODs stay under ~30 MB RAM
    nperseg = max(256, int(round(sample_rate * 0.04)))
    noverlap = nperseg // 2
    stft_block_sec = 300
    block_samples = max(step_samples, int(stft_block_sec * sample_rate))
    # Align block size to whole step windows
    block_samples = max(step_samples, (block_samples // step_samples) * step_samples)

    stft_time_chunks: list[np.ndarray] = []
    centroid_chunks: list[np.ndarray] = []
    low_ratio_chunks: list[np.ndarray] = []
    flux_chunks: list[np.ndarray] = []

    for b_start in range(0, samples.size, block_samples):
        b_seg = samples[b_start : min(samples.size, b_start + block_samples)]
        if b_seg.size < nperseg:
            continue
        freqs, b_times, zxx = stft(
            b_seg,
            fs=sample_rate,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            boundary=None,
        )
        mag = np.abs(zxx)
        power = mag * mag
        power_sum = np.sum(power, axis=0) + 1e-12
        low_mask = freqs <= 250.0

        stft_time_chunks.append(b_times + (b_start / sample_rate))
        centroid_chunks.append(np.sum(freqs[:, None] * power, axis=0) / power_sum)
        low_ratio_chunks.append(np.sum(power[low_mask, :], axis=0) / power_sum)
        if mag.shape[1] >= 2:
            diff_mag = np.maximum(0.0, mag[:, 1:] - mag[:, :-1])
            flux_chunks.append(np.concatenate(([0.0], np.mean(diff_mag, axis=0))))
        else:
            flux_chunks.append(np.zeros(mag.shape[1], dtype=np.float64))

    if stft_time_chunks:
        stft_times = np.concatenate(stft_time_chunks)
        centroid_frames = np.concatenate(centroid_chunks)
        low_ratio_frames = np.concatenate(low_ratio_chunks)
        flux_frames = np.concatenate(flux_chunks)
    else:
        stft_times = np.zeros(0, dtype=np.float64)
        centroid_frames = np.zeros(0, dtype=np.float64)
        low_ratio_frames = np.zeros(0, dtype=np.float64)
        flux_frames = np.zeros(0, dtype=np.float64)

    env_rate = 50.0
    env_hop = max(1, int(round(sample_rate / env_rate)))
    usable_env = (samples.size // env_hop) * env_hop
    if usable_env > 0:
        env_blocks = samples[:usable_env].reshape(-1, env_hop)
        env_50hz = np.sqrt(np.mean(env_blocks * env_blocks, axis=1))
    else:
        env_50hz = np.zeros(0, dtype=np.float32)

    if analysis_mode in ("voice", "mixed"):
        pitch_times, pitch_vals = estimate_pitch_track_vad_gated(
            samples=samples,
            sample_rate=sample_rate,
            speech_intervals=speech_intervals,
            fmin_hz=cfg.pitch_min_hz,
            fmax_hz=cfg.pitch_max_hz,
            frame_ms=cfg.pitch_frame_ms,
            hop_ms=cfg.pitch_hop_ms,
            yin_threshold=cfg.yin_threshold,
        )
    else:
        pitch_times = np.zeros(0, dtype=np.float64)
        pitch_vals = np.zeros(0, dtype=np.float64)

    word_mids = np.array(
        [0.5 * (w.start + w.end) for w in (words or []) if w.end >= w.start],
        dtype=np.float64,
    )

    points: list[AudioTimelinePoint] = []
    for idx in range(n_windows):
        t_start = idx * step
        t_end = min(total_duration, (idx + 1) * step)
        t_mid = 0.5 * (t_start + t_end)

        s0 = idx * step_samples
        s1 = min(samples.size, s0 + step_samples)
        chunk = samples[s0:s1]
        if chunk.size == 0:
            continue

        rms_lin = float(np.sqrt(np.mean(chunk * chunk)))
        peak_lin = float(np.max(np.abs(chunk)))
        rms_db = _dbfs(rms_lin)
        peak_db = _dbfs(peak_lin)

        stft_mask = (stft_times >= t_start) & (stft_times < t_end)
        if np.any(stft_mask):
            centroid = float(np.mean(centroid_frames[stft_mask]))
            low_ratio = float(np.mean(low_ratio_frames[stft_mask]))
            flux = float(np.max(flux_frames[stft_mask]))
        else:
            centroid = 0.0
            low_ratio = 0.0
            flux = 0.0

        if speech_intervals is not None:
            is_speech = any(
                (iv.end_seconds > t_start) and (iv.start_seconds < t_end)
                for iv in speech_intervals
            )
        else:
            is_speech = rms_db > -42.0

        pitch_hz: float | None = None
        if pitch_times.size > 0:
            p_mask = (pitch_times >= t_start) & (pitch_times < t_end)
            if np.any(p_mask):
                valid_p = pitch_vals[p_mask]
                valid_p = valid_p[~np.isnan(valid_p)]
                if valid_p.size > 0:
                    pitch_hz = round(float(np.median(valid_p)), 2)

        speech_rate = 0.0
        if word_mids.size > 0:
            w_lo = max(0.0, t_mid - 1.0)
            w_hi = min(total_duration, t_mid + 1.0)
            span = max(0.5, w_hi - w_lo)
            count = int(np.sum((word_mids >= w_lo) & (word_mids <= w_hi)))
            speech_rate = round(count / span, 3)

        laugh_score = 0.0
        if analysis_mode in ("voice", "mixed") and rms_db > -42.0 and env_50hz.size >= 24:
            env_idx = min(env_50hz.size - 1, int(round(t_mid * env_rate)))
            laugh_score = _compute_laughter_modulation_score(env_50hz, env_idx, env_rate_hz=env_rate)

        points.append(
            AudioTimelinePoint(
                time_seconds=round(t_start, 4),
                rms_dbfs=rms_db,
                peak_dbfs=peak_db,
                pitch_hz=pitch_hz,
                spectral_centroid_hz=round(centroid, 1),
                low_band_ratio=round(low_ratio, 4),
                onset_flux=round(flux, 5),
                laughter_mod_score=laugh_score,
                is_speech=is_speech,
                speech_rate_wps=speech_rate,
            )
        )

    return points
