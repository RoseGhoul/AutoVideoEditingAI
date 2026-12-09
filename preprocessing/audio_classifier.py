"""Streaming multi-track audio profiler and role classifier (including OBS full-mix detection)."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from schemas.phase1 import AudioStreamMetadata, AudioTrackRole, ExtractedAudioTrack

VALID_AUDIO_ROLES: set[str] = {
    "mic",
    "discord_voice",
    "game_audio",
    "full_mix",
    "music",
    "silent_unused",
    "unclassified",
}

_SILENCE_FRAME_DBFS = -48.0
_SILENT_TRACK_RMS_DBFS = -60.0
_ENV_RATE_HZ = 10  # 100 ms envelope bins (720 KB per 2-hour track)


@dataclass
class _TrackAcousticProfile:
    audio_track_index: int
    sample_rate: int
    duration_seconds: float
    rms_dbfs: float
    peak_dbfs: float
    silence_ratio: float
    speech_band_ratio: float
    dynamic_burstiness: float
    envelope_10hz: np.ndarray


def _dbfs(linear_amp: float) -> float:
    if linear_amp <= 1e-6:
        return -120.0
    return round(20.0 * math.log10(linear_amp), 2)


def analyze_wav_streaming(wav_path: Path, chunk_seconds: int = 30) -> _TrackAcousticProfile:
    """Compute acoustic stats and a compact 10 Hz RMS envelope in fixed-memory chunks."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()

        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {wav_path}")

        duration_sec = (total_frames / sample_rate) if sample_rate > 0 else 0.0
        chunk_frames = max(sample_rate * chunk_seconds, sample_rate)
        frame_50ms = max(1, int(sample_rate * 0.05))
        env_hop = max(1, int(sample_rate / _ENV_RATE_HZ))

        sum_sq = 0.0
        total_samples = 0
        peak_abs = 0.0
        silent_50ms = 0
        total_50ms = 0

        speech_band_energy = 0.0
        total_band_energy = 0.0
        active_frame_rms: list[float] = []
        envelope_chunks: list[np.ndarray] = []

        while True:
            raw = wf.readframes(chunk_frames)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels).mean(axis=1)
            if samples.size == 0:
                continue

            total_samples += int(samples.size)
            sum_sq += float(np.dot(samples, samples))
            chunk_peak = float(np.max(np.abs(samples)))
            if chunk_peak > peak_abs:
                peak_abs = chunk_peak

            # 50 ms frame energy & silence stats
            usable_50 = (samples.size // frame_50ms) * frame_50ms
            if usable_50 > 0:
                blocks = samples[:usable_50].reshape(-1, frame_50ms)
                rms_blocks = np.sqrt(np.mean(blocks * blocks, axis=1))
                thresh_lin = 10.0 ** (_SILENCE_FRAME_DBFS / 20.0)
                active_mask = rms_blocks >= thresh_lin
                total_50ms += int(rms_blocks.size)
                silent_50ms += int(np.sum(~active_mask))

                active_vals = rms_blocks[active_mask]
                if active_vals.size > 0:
                    active_frame_rms.extend(active_vals.tolist())
                    # Compute FFT speech-band ratio (300-3400 Hz) on active 50ms blocks
                    active_blocks = blocks[active_mask]
                    # Cap per-chunk FFT frames for speed on very long files
                    if active_blocks.shape[0] > 120:
                        step = max(1, active_blocks.shape[0] // 120)
                        active_blocks = active_blocks[::step]
                    window = np.hanning(frame_50ms).astype(np.float32)
                    spec = np.abs(np.fft.rfft(active_blocks * window, axis=1)) ** 2
                    freqs = np.fft.rfftfreq(frame_50ms, d=1.0 / sample_rate)
                    voice_mask = (freqs >= 300.0) & (freqs <= 3400.0)
                    speech_band_energy += float(np.sum(spec[:, voice_mask]))
                    total_band_energy += float(np.sum(spec))

            # 10 Hz RMS envelope for cross-track correlation
            usable_env = (samples.size // env_hop) * env_hop
            if usable_env > 0:
                env_blocks = samples[:usable_env].reshape(-1, env_hop)
                env_rms = np.sqrt(np.mean(env_blocks * env_blocks, axis=1))
                envelope_chunks.append(env_rms.astype(np.float32))

    rms_lin = math.sqrt(sum_sq / total_samples) if total_samples > 0 else 0.0
    silence_ratio = (silent_50ms / total_50ms) if total_50ms > 0 else 1.0
    speech_ratio = (speech_band_energy / total_band_energy) if total_band_energy > 1e-12 else 0.0

    burstiness = 0.0
    if len(active_frame_rms) >= 5:
        arr = np.asarray(active_frame_rms, dtype=np.float32)
        median = float(np.median(arr))
        if median > 1e-6:
            burstiness = float(np.std(arr) / median)

    envelope = (
        np.concatenate(envelope_chunks) if envelope_chunks else np.zeros(0, dtype=np.float32)
    )
    return _TrackAcousticProfile(
        audio_track_index=0,
        sample_rate=sample_rate,
        duration_seconds=round(duration_sec, 6),
        rms_dbfs=_dbfs(rms_lin),
        peak_dbfs=_dbfs(peak_abs),
        silence_ratio=round(silence_ratio, 4),
        speech_band_ratio=round(speech_ratio, 4),
        dynamic_burstiness=round(burstiness, 4),
        envelope_10hz=envelope,
    )


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size)
    if n < 10:
        return 0.0
    x = a[:n].astype(np.float64)
    y = b[:n].astype(np.float64)
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def _infer_title_hint(title: str) -> AudioTrackRole | None:
    lower = (title or "").lower()
    if any(k in lower for k in ("full mix", "master", "all audio", "stream mix", "combined")):
        return "full_mix"
    if any(k in lower for k in ("mic", "voice", "commentary", "narrat", "host")):
        return "mic"
    if any(k in lower for k in ("discord", "comms", "party", "team", "chat", "voip")):
        return "discord_voice"
    if any(k in lower for k in ("game", "desktop", "system", "gameplay", "sfx")):
        return "game_audio"
    if any(k in lower for k in ("music", "bgm", "spotify", "song")):
        return "music"
    return None


def classify_extracted_tracks(
    audio_streams: list[AudioStreamMetadata],
    extracted_wavs: dict[int, Path],
    chunk_seconds: int = 30,
    track_role_overrides: dict[int, str] | None = None,
) -> list[ExtractedAudioTrack]:
    """Analyze extracted WAV tracks, detect redundant OBS full-mix tracks, and assign roles."""
    overrides = track_role_overrides or {}
    profiles: dict[int, _TrackAcousticProfile] = {}

    for stream in audio_streams:
        wav_path = extracted_wavs[stream.audio_track_index]
        profile = analyze_wav_streaming(wav_path, chunk_seconds=chunk_seconds)
        profile.audio_track_index = stream.audio_track_index
        profiles[stream.audio_track_index] = profile

    # Identify active (non-silent) tracks for cross-track composite correlation.
    active_indices = [
        s.audio_track_index
        for s in audio_streams
        if profiles[s.audio_track_index].rms_dbfs > _SILENT_TRACK_RMS_DBFS
        and profiles[s.audio_track_index].silence_ratio < 0.995
    ]

    # Compute pairwise correlation matrix among active tracks.
    pairwise_corr: dict[tuple[int, int], float] = {}
    for i, idx_a in enumerate(active_indices):
        for idx_b in active_indices[i + 1 :]:
            r = _pearson_corr(profiles[idx_a].envelope_10hz, profiles[idx_b].envelope_10hz)
            pairwise_corr[(idx_a, idx_b)] = r
            pairwise_corr[(idx_b, idx_a)] = r

    # Detect composite full-mix tracks (e.g., OBS Track 1 = Mic + Game + Discord).
    detected_mix_sources: dict[int, list[int]] = {}
    if len(active_indices) >= 3:
        for candidate in active_indices:
            others = [idx for idx in active_indices if idx != candidate]
            # Check correlation with quadrature energy sum of the other active tracks
            min_len = min(profiles[idx].envelope_10hz.size for idx in [candidate, *others])
            if min_len < 10:
                continue
            cand_env = profiles[candidate].envelope_10hz[:min_len]
            sum_sq = np.zeros(min_len, dtype=np.float64)
            correlated_sources: list[int] = []
            for other in others:
                other_env = profiles[other].envelope_10hz[:min_len].astype(np.float64)
                sum_sq += other_env * other_env
                if pairwise_corr.get((candidate, other), 0.0) >= 0.25:
                    correlated_sources.append(other)
            composite_env = np.sqrt(sum_sq)
            comp_corr = _pearson_corr(cand_env, composite_env)
            if comp_corr >= 0.85 and len(correlated_sources) >= 2:
                detected_mix_sources[candidate] = correlated_sources

    # Detect near-identical duplicate active tracks (e.g., when only one source is active
    # and OBS routes it identically to both a dedicated track and a full-mix track).
    stream_by_idx = {s.audio_track_index: s for s in audio_streams}
    detected_duplicates: dict[int, tuple[int, float]] = {}
    for i, idx_a in enumerate(active_indices):
        if idx_a in detected_mix_sources or idx_a in detected_duplicates:
            continue
        for idx_b in active_indices[i + 1 :]:
            if idx_b in detected_mix_sources or idx_b in detected_duplicates:
                continue
            r = pairwise_corr.get((idx_a, idx_b), 0.0)
            rms_diff = abs(profiles[idx_a].rms_dbfs - profiles[idx_b].rms_dbfs)
            if r >= 0.985 and rms_diff <= 1.5:
                hint_a = _infer_title_hint(stream_by_idx[idx_a].title)
                hint_b = _infer_title_hint(stream_by_idx[idx_b].title)
                # Prefer marking whichever track is titled as a mix; otherwise mark the later track.
                if hint_a == "full_mix" and hint_b != "full_mix":
                    detected_duplicates[idx_a] = (idx_b, r)
                    break
                detected_duplicates[idx_b] = (idx_a, r)

    results: list[ExtractedAudioTrack] = []
    for stream in audio_streams:
        idx = stream.audio_track_index
        p = profiles[idx]
        wav_path = extracted_wavs[idx]

        correlated_with = sorted(
            other
            for other in active_indices
            if other != idx and pairwise_corr.get((idx, other), 0.0) >= 0.35
        )

        # Apply explicit user override first if provided.
        if idx in overrides:
            override_role = overrides[idx].strip().lower()
            if override_role not in VALID_AUDIO_ROLES:
                raise ValueError(
                    f"Invalid track role override '{override_role}' for track {idx}. "
                    f"Allowed: {sorted(VALID_AUDIO_ROLES)}"
                )
            role: AudioTrackRole = override_role  # type: ignore[assignment]
            confidence = 1.0
            reason = f"Explicit user role override: {role}"
            is_mix = role == "full_mix"
            user_overridden = True
        elif p.rms_dbfs <= _SILENT_TRACK_RMS_DBFS or p.silence_ratio >= 0.995:
            role = "silent_unused"
            confidence = 0.98
            reason = (
                f"Track is effectively silent (RMS={p.rms_dbfs} dBFS, "
                f"silence={p.silence_ratio * 100:.1f}%)."
            )
            is_mix = False
            user_overridden = False
        elif idx in detected_mix_sources:
            role = "full_mix"
            confidence = 0.92
            reason = (
                f"Envelope matches composite sum of tracks {detected_mix_sources[idx]} "
                f"(likely redundant OBS full-mix track)."
            )
            is_mix = True
            user_overridden = False
        elif idx in detected_duplicates:
            primary_idx, dup_corr = detected_duplicates[idx]
            role = "full_mix"
            confidence = 0.95
            reason = (
                f"Near-identical duplicate of track A{primary_idx} (envelope corr={dup_corr:.4f}); "
                f"flagged redundant to prevent double transcription and audio doubling."
            )
            is_mix = True
            user_overridden = False
        else:
            title_hint = _infer_title_hint(stream.title)
            if title_hint is not None:
                role = title_hint
                confidence = 0.85
                reason = f"Inferred from stream title '{stream.title}' + active signal."
                is_mix = role == "full_mix"
            elif len(active_indices) == 1:
                # Single active audio track in file: keep generic/mixed classification
                if p.speech_band_ratio >= 0.65 and p.silence_ratio >= 0.25:
                    role = "mic"
                    confidence = 0.65
                    reason = (
                        f"Sole active track with strong voice-band energy "
                        f"({p.speech_band_ratio:.2f}) and speech pauses ({p.silence_ratio:.2f})."
                    )
                else:
                    role = "unclassified"
                    confidence = 0.55
                    reason = (
                        f"Sole active track (mixed/broadband audio: "
                        f"speech_band={p.speech_band_ratio:.2f}, silence={p.silence_ratio:.2f})."
                    )
                is_mix = False
            else:
                # Multi-track heuristic separation between voice vs broadband game/music tracks
                if p.speech_band_ratio >= 0.60 and p.silence_ratio >= 0.20:
                    role = "mic"
                    confidence = 0.72
                    reason = (
                        f"Voice-dominant spectrum (speech_band={p.speech_band_ratio:.2f}) "
                        f"with conversational pauses (silence={p.silence_ratio:.2f})."
                    )
                elif p.silence_ratio < 0.15 and p.dynamic_burstiness < 0.85:
                    role = "game_audio"
                    confidence = 0.70
                    reason = (
                        f"Continuous broadband audio bed (silence={p.silence_ratio:.2f}, "
                        f"speech_band={p.speech_band_ratio:.2f})."
                    )
                elif p.speech_band_ratio < 0.50:
                    role = "game_audio"
                    confidence = 0.68
                    reason = (
                        f"Broadband non-voice spectrum (speech_band={p.speech_band_ratio:.2f})."
                    )
                else:
                    role = "unclassified"
                    confidence = 0.50
                    reason = (
                        f"Ambiguous active track (speech_band={p.speech_band_ratio:.2f}, "
                        f"silence={p.silence_ratio:.2f}, burstiness={p.dynamic_burstiness:.2f})."
                    )
                is_mix = False
            user_overridden = False

        results.append(
            ExtractedAudioTrack(
                audio_track_index=idx,
                stream_index=stream.stream_index,
                title=stream.title,
                channels_source=stream.channels,
                sample_rate_source=stream.sample_rate,
                analysis_wav_path=str(wav_path.resolve()),
                analysis_sample_rate=p.sample_rate,
                duration_seconds=p.duration_seconds,
                rms_dbfs=p.rms_dbfs,
                peak_dbfs=p.peak_dbfs,
                silence_ratio=p.silence_ratio,
                speech_band_ratio=p.speech_band_ratio,
                dynamic_burstiness=p.dynamic_burstiness,
                role=role,
                role_confidence=confidence,
                role_reason=reason,
                is_redundant_mix=is_mix,
                correlated_with_tracks=correlated_with,
                enabled_for_transcription=False,
                enabled_for_timeline=not (is_mix or role == "silent_unused"),
                user_overridden=user_overridden,
            )
        )

    # Decide which tracks should be transcribed in Phase 2:
    # - Always transcribe dedicated `mic` and `discord_voice` tracks.
    # - If NO dedicated voice track was detected, fall back to transcribing non-silent,
    #   non-redundant tracks (e.g., single-track recordings or unclassified commentary).
    dedicated_voice = [t for t in results if t.role in ("mic", "discord_voice")]
    if dedicated_voice:
        for t in dedicated_voice:
            t.enabled_for_transcription = True
    else:
        for t in results:
            if t.role != "silent_unused" and not t.is_redundant_mix:
                t.enabled_for_transcription = True

    return results
