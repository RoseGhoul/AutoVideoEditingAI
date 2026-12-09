"""Fast FFT-accelerated YIN pitch estimation with VAD gating."""

from __future__ import annotations

import math

import numpy as np

from schemas.phase2 import SpeechInterval


def hz_to_semitone_delta(pitch_hz: float, baseline_hz: float) -> float:
    """Return signed semitone difference between `pitch_hz` and `baseline_hz`."""
    if pitch_hz <= 0 or baseline_hz <= 0:
        return 0.0
    return round(12.0 * math.log2(pitch_hz / baseline_hz), 3)


def estimate_pitch_yin_frame(
    frame: np.ndarray,
    sample_rate: int,
    fmin_hz: float = 75.0,
    fmax_hz: float = 650.0,
    yin_threshold: float = 0.15,
    min_rms_dbfs: float = -45.0,
) -> float | None:
    """Estimate fundamental frequency (Hz) of one mono float32 frame using FFT-accelerated YIN."""
    n = frame.size
    if n < 64 or sample_rate <= 0:
        return None

    rms = float(np.sqrt(np.mean(frame * frame)))
    if rms <= 10.0 ** (min_rms_dbfs / 20.0):
        return None

    tau_min = max(2, int(sample_rate / fmax_hz))
    tau_max = min(n // 2, int(math.ceil(sample_rate / fmin_hz)))
    if tau_max <= tau_min + 2:
        return None

    w = n - tau_max
    if w < 32:
        return None

    # Exact YIN difference function via FFT cross-correlation:
    # d(tau) = E0 + E(tau) - 2 * corr(x[:W], x[tau:tau+W])
    x = frame.astype(np.float64)
    x = x - np.mean(x)
    x_head = x[:w]

    n_fft = 1 << (n + w - 1).bit_length()
    fft_x = np.fft.rfft(x, n=n_fft)
    fft_h = np.fft.rfft(x_head, n=n_fft)
    corr = np.fft.irfft(fft_x * np.conj(fft_h), n=n_fft)[: tau_max + 1]

    sq = x * x
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    energy_0 = csum[w]
    taus = np.arange(0, tau_max + 1)
    energy_tau = csum[taus + w] - csum[taus]

    diff = np.maximum(0.0, energy_0 + energy_tau - 2.0 * corr)
    diff[0] = 0.0

    # Cumulative mean normalized difference (CMND)
    cmnd = np.ones(tau_max + 1, dtype=np.float64)
    running_sum = np.cumsum(diff[1:])
    nonzero = running_sum > 1e-12
    tau_idx = np.arange(1, tau_max + 1, dtype=np.float64)
    cmnd[1:][nonzero] = diff[1:][nonzero] * tau_idx[nonzero] / running_sum[nonzero]

    # Search for first local minimum below threshold in [tau_min, tau_max]
    best_tau: int | None = None
    tau = tau_min
    while tau < tau_max:
        if cmnd[tau] < yin_threshold:
            while tau + 1 < tau_max and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            best_tau = tau
            break
        tau += 1

    if best_tau is None:
        sub = cmnd[tau_min : tau_max + 1]
        rel_idx = int(np.argmin(sub))
        if sub[rel_idx] < min(0.28, yin_threshold * 1.6):
            best_tau = tau_min + rel_idx
        else:
            return None

    # Parabolic interpolation around best_tau for sub-sample precision
    refined_tau = float(best_tau)
    if 1 <= best_tau < tau_max:
        y_prev = cmnd[best_tau - 1]
        y_curr = cmnd[best_tau]
        y_next = cmnd[best_tau + 1]
        denom = y_prev - 2.0 * y_curr + y_next
        if abs(denom) > 1e-12:
            delta = 0.5 * (y_prev - y_next) / denom
            if abs(delta) <= 1.0:
                refined_tau = best_tau + delta

    if refined_tau <= 0:
        return None
    f0 = sample_rate / refined_tau
    if fmin_hz <= f0 <= fmax_hz:
        return float(f0)
    return None


def estimate_pitch_track_vad_gated(
    samples: np.ndarray,
    sample_rate: int,
    speech_intervals: list[SpeechInterval] | None = None,
    fmin_hz: float = 75.0,
    fmax_hz: float = 650.0,
    frame_ms: int = 40,
    hop_ms: int = 20,
    yin_threshold: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute voiced pitch (Hz) on frames, skipping non-speech intervals for speed."""
    frame_len = max(128, int(round(sample_rate * frame_ms / 1000.0)))
    hop_len = max(64, int(round(sample_rate * hop_ms / 1000.0)))
    if samples.size < frame_len:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    n_frames = 1 + (samples.size - frame_len) // hop_len
    times = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * frame_len) / sample_rate
    pitches = np.full(n_frames, np.nan, dtype=np.float64)

    if speech_intervals is not None:
        if not speech_intervals:
            return times, pitches
        active_mask = np.zeros(n_frames, dtype=bool)
        for iv in speech_intervals:
            active_mask |= (times >= iv.start_seconds - 0.05) & (times <= iv.end_seconds + 0.05)
        frame_indices = np.flatnonzero(active_mask)
    else:
        frame_indices = np.arange(n_frames)

    for idx in frame_indices:
        start = int(idx) * hop_len
        frame = samples[start : start + frame_len]
        f0 = estimate_pitch_yin_frame(
            frame=frame,
            sample_rate=sample_rate,
            fmin_hz=fmin_hz,
            fmax_hz=fmax_hz,
            yin_threshold=yin_threshold,
        )
        if f0 is not None:
            pitches[idx] = f0

    return times, pitches
