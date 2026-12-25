"""Vocal baseline modeling, acoustic event classification, and cross-track intensity fusion."""

from __future__ import annotations

import numpy as np

from agents.audio_analyst.pitch import hz_to_semitone_delta
from core.config import AudioAnalysisConfig
from schemas.phase3 import (
    AcousticEvent,
    AudioEventType,
    AudioTimelinePoint,
    CombinedIntensityPoint,
    TrackAnalysisMode,
    TrackAudioIntelligence,
    VocalBaseline,
)


def _robust_median_mad(values: list[float], min_mad: float) -> tuple[float, float]:
    if not values:
        return 0.0, min_mad
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(1.4826 * np.median(np.abs(arr - med)))
    return med, max(mad, min_mad)


def _clamp01(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 4)


def compute_vocal_baseline(
    audio_track_index: int,
    speaker_label: str,
    points: list[AudioTimelinePoint],
) -> VocalBaseline:
    """Build a robust median/MAD baseline from active speech/voiced windows."""
    speech_pts = [p for p in points if p.is_speech and p.rms_dbfs > -55.0]
    if not speech_pts:
        speech_pts = [p for p in points if p.rms_dbfs > -50.0]

    pitch_vals = [p.pitch_hz for p in speech_pts if p.pitch_hz is not None and p.pitch_hz > 0]
    rms_vals = [p.rms_dbfs for p in speech_pts]
    rate_vals = [p.speech_rate_wps for p in speech_pts if p.speech_rate_wps > 0]

    med_pitch: float | None = None
    mad_pitch: float | None = None
    p90_pitch: float | None = None
    if len(pitch_vals) >= 3:
        med_p, mad_p = _robust_median_mad(pitch_vals, min_mad=8.0)
        med_pitch = round(med_p, 2)
        mad_pitch = round(mad_p, 2)
        p90_pitch = round(float(np.percentile(pitch_vals, 90)), 2)

    med_rms, mad_rms = _robust_median_mad(rms_vals, min_mad=2.5) if rms_vals else (-60.0, 3.0)
    med_rate, mad_rate = _robust_median_mad(rate_vals, min_mad=0.5) if rate_vals else (0.0, 0.5)

    return VocalBaseline(
        audio_track_index=audio_track_index,
        speaker_label=speaker_label,
        voiced_windows=len(pitch_vals),
        speech_windows=len(speech_pts),
        median_pitch_hz=med_pitch,
        mad_pitch_hz=mad_pitch,
        p90_pitch_hz=p90_pitch,
        median_rms_dbfs=round(med_rms, 2),
        mad_rms_dbfs=round(mad_rms, 2),
        median_speech_rate_wps=round(med_rate, 3),
        mad_speech_rate_wps=round(mad_rate, 3),
        valid=len(speech_pts) >= 3,
    )


def _merge_event_spans(
    raw_windows: list[tuple[AudioEventType, int, float, float, str]],
    points: list[AudioTimelinePoint],
    step_seconds: float,
    track_index: int,
    track_role: str,
    speaker_label: str,
    min_duration: float,
    merge_gap: float,
) -> list[AcousticEvent]:
    """Merge consecutive/nearby detections of the same event type into clean intervals."""
    if not raw_windows:
        return []

    by_type: dict[AudioEventType, list[tuple[int, float, float, str]]] = {}
    for ev_type, idx, conf, intensity, reason in raw_windows:
        by_type.setdefault(ev_type, []).append((idx, conf, intensity, reason))

    events: list[AcousticEvent] = []
    for ev_type, hits in by_type.items():
        hits.sort(key=lambda x: x[0])
        clusters: list[list[tuple[int, float, float, str]]] = [[hits[0]]]
        for hit in hits[1:]:
            prev_end_t = (clusters[-1][-1][0] + 1) * step_seconds
            curr_start_t = hit[0] * step_seconds
            if curr_start_t - prev_end_t <= merge_gap + 1e-6:
                clusters[-1].append(hit)
            else:
                clusters.append([hit])

        effective_min_dur = min(min_duration, 0.25) if ev_type == "game_impact" else min_duration
        for cluster in clusters:
            start_idx = cluster[0][0]
            end_idx = cluster[-1][0]
            start_t = round(points[start_idx].time_seconds, 4)
            end_t = round(points[end_idx].time_seconds + step_seconds, 4)
            if (end_t - start_t) + 1e-6 < effective_min_dur:
                continue

            peak_entry = max(cluster, key=lambda h: (h[2], h[1]))
            peak_pt = points[peak_entry[0]]
            mean_conf = float(np.mean([h[1] for h in cluster]))
            peak_conf = max(h[1] for h in cluster)
            conf = _clamp01(0.5 * mean_conf + 0.5 * peak_conf)
            peak_intensity = _clamp01(max(h[2] for h in cluster))

            events.append(
                AcousticEvent(
                    track_index=track_index,
                    track_role=track_role,
                    speaker_label=speaker_label,
                    event_type=ev_type,
                    start_seconds=start_t,
                    end_seconds=end_t,
                    peak_seconds=round(peak_pt.time_seconds + 0.5 * step_seconds, 4),
                    confidence=conf,
                    intensity=peak_intensity,
                    peak_rms_dbfs=peak_pt.rms_dbfs,
                    peak_pitch_hz=peak_pt.pitch_hz,
                    pitch_semitones_vs_baseline=peak_pt.pitch_semitones_vs_baseline,
                    reason=peak_entry[3],
                )
            )

    events.sort(key=lambda e: (e.start_seconds, -e.intensity))
    return events


def analyze_track_points(
    points: list[AudioTimelinePoint],
    audio_track_index: int,
    track_role: str,
    speaker_label: str,
    analysis_mode: TrackAnalysisMode,
    cfg: AudioAnalysisConfig,
    step_seconds: float,
) -> tuple[VocalBaseline | None, list[AudioTimelinePoint], list[AcousticEvent]]:
    """Score per-window emotional intensity and detect acoustic events for one track."""
    if not points:
        return None, [], []

    baseline: VocalBaseline | None = None
    if analysis_mode in ("voice", "mixed"):
        baseline = compute_vocal_baseline(audio_track_index, speaker_label, points)

    active_rms = [p.rms_dbfs for p in points if p.rms_dbfs > -65.0]
    med_all_rms, mad_all_rms = (
        _robust_median_mad(active_rms, min_mad=3.0) if active_rms else (-60.0, 3.0)
    )
    flux_vals = [p.onset_flux for p in points if p.onset_flux > 0]
    med_flux, mad_flux = (
        _robust_median_mad(flux_vals, min_mad=0.002) if flux_vals else (0.0, 0.002)
    )

    ref_rms = (
        baseline.median_rms_dbfs
        if (baseline and baseline.valid and analysis_mode == "voice")
        else med_all_rms
    )
    ref_mad = (
        baseline.mad_rms_dbfs
        if (baseline and baseline.valid and analysis_mode == "voice")
        else mad_all_rms
    )

    scored_points: list[AudioTimelinePoint] = []
    raw_hits: list[tuple[AudioEventType, int, float, float, str]] = []

    for idx, pt in enumerate(points):
        energy_z = round((pt.rms_dbfs - ref_rms) / max(ref_mad, 1.5), 3) if pt.rms_dbfs > -90.0 else -5.0
        flux_z = (pt.onset_flux - med_flux) / max(mad_flux, 0.002)

        semi_delta: float | None = None
        if baseline and baseline.median_pitch_hz and pt.pitch_hz:
            semi_delta = hz_to_semitone_delta(pt.pitch_hz, baseline.median_pitch_hz)

        if analysis_mode == "voice":
            energy_comp = _clamp01((energy_z + 0.5) / 3.5) if pt.rms_dbfs > -55.0 else 0.0
            pitch_comp = _clamp01((semi_delta or 0.0) / 7.0)
            rate_comp = (
                _clamp01((pt.speech_rate_wps - baseline.median_speech_rate_wps) / 2.5)
                if (baseline and baseline.median_speech_rate_wps > 0 and pt.speech_rate_wps > 0)
                else 0.0
            )
            laugh_comp = pt.laughter_mod_score
            intensity = _clamp01(
                0.45 * energy_comp + 0.25 * pitch_comp + 0.15 * laugh_comp + 0.15 * rate_comp
            )
        elif analysis_mode == "game":
            energy_comp = _clamp01((energy_z + 0.5) / 3.5) if pt.rms_dbfs > -55.0 else 0.0
            flux_comp = _clamp01(flux_z / 4.5)
            bass_comp = _clamp01(pt.low_band_ratio / 0.65)
            intensity = _clamp01(0.45 * energy_comp + 0.40 * flux_comp + 0.15 * bass_comp)
        else:
            energy_comp = _clamp01((energy_z + 0.5) / 3.5) if pt.rms_dbfs > -55.0 else 0.0
            pitch_comp = _clamp01((semi_delta or 0.0) / 7.0)
            flux_comp = _clamp01(flux_z / 4.5)
            intensity = _clamp01(0.45 * energy_comp + 0.25 * flux_comp + 0.20 * pitch_comp + 0.10 * pt.laughter_mod_score)

        updated = pt.model_copy(
            update={
                "energy_z_score": energy_z,
                "pitch_semitones_vs_baseline": semi_delta,
                "emotional_intensity": intensity,
            }
        )
        scored_points.append(updated)

        if analysis_mode in ("voice", "mixed") and updated.rms_dbfs > -50.0:
            high_pitch_scream = semi_delta is not None and semi_delta >= cfg.pitch_semitones_scream
            clipped_scream = updated.spectral_centroid_hz >= 1900.0 and energy_z >= cfg.energy_z_scream + 0.4
            if energy_z >= cfg.energy_z_scream and updated.rms_dbfs >= -20.0 and (high_pitch_scream or clipped_scream):
                conf = _clamp01(0.65 + 0.10 * min(3.0, energy_z - cfg.energy_z_scream) + (0.15 if high_pitch_scream else 0.05))
                raw_hits.append(
                    (
                        "scream",
                        idx,
                        conf,
                        max(intensity, 0.85),
                        f"Loud vocal peak (z={energy_z:.1f}, {updated.rms_dbfs:.1f} dBFS, Δpitch={semi_delta} st).",
                    )
                )
            elif (
                updated.laughter_mod_score >= cfg.laughter_mod_threshold
                and updated.rms_dbfs >= -30.0
                and energy_z >= 0.7
                and (
                    energy_z >= 1.1
                    or (semi_delta is not None and semi_delta >= 1.5)
                    or updated.laughter_mod_score >= cfg.laughter_mod_threshold + 0.15
                )
            ):
                conf = _clamp01(0.55 + 0.45 * updated.laughter_mod_score)
                raw_hits.append(
                    (
                        "laughter",
                        idx,
                        conf,
                        max(intensity, 0.70),
                        f"Rhythmic syllabic modulation detected (score={updated.laughter_mod_score:.2f}, z={energy_z:.1f}).",
                    )
                )
            elif energy_z >= cfg.energy_z_excitement and (
                (semi_delta is not None and semi_delta >= cfg.pitch_semitones_excitement)
                or energy_z >= cfg.energy_z_excitement + 0.8
            ):
                conf = _clamp01(0.55 + 0.12 * min(3.0, energy_z - cfg.energy_z_excitement))
                raw_hits.append(
                    (
                        "excitement",
                        idx,
                        conf,
                        max(intensity, 0.65),
                        f"Elevated vocal energy and pitch (z={energy_z:.1f}, Δpitch={semi_delta} st).",
                    )
                )
            if (
                baseline
                and baseline.median_speech_rate_wps > 0
                and updated.speech_rate_wps >= max(3.5, baseline.median_speech_rate_wps * 1.45)
            ):
                conf = _clamp01(0.60 + 0.10 * (updated.speech_rate_wps - 3.5))
                raw_hits.append(
                    (
                        "rapid_speech",
                        idx,
                        conf,
                        max(intensity, 0.60),
                        f"Rapid commentary ({updated.speech_rate_wps:.2f} wps vs baseline {baseline.median_speech_rate_wps:.2f} wps).",
                    )
                )
            if (
                analysis_mode == "voice"
                and updated.is_speech
                and baseline
                and baseline.valid
                and energy_z <= -1.2
                and -48.0 <= updated.rms_dbfs <= -28.0
            ):
                conf = _clamp01(0.55 + 0.10 * min(2.0, abs(energy_z + 1.2)))
                raw_hits.append(
                    (
                        "whisper_tension",
                        idx,
                        conf,
                        0.45,
                        f"Quiet spoken tension (z={energy_z:.1f}, {updated.rms_dbfs:.1f} dBFS).",
                    )
                )

        if analysis_mode in ("game", "mixed") and updated.rms_dbfs > -50.0:
            if flux_z >= cfg.game_impact_flux_z and energy_z >= 1.2:
                conf = _clamp01(0.60 + 0.08 * min(4.0, flux_z - cfg.game_impact_flux_z))
                raw_hits.append(
                    (
                        "game_impact",
                        idx,
                        conf,
                        max(intensity, 0.75),
                        f"Sharp acoustic impact transient (flux_z={flux_z:.1f}, low_band={updated.low_band_ratio:.2f}).",
                    )
                )
            elif intensity >= cfg.game_action_intensity_threshold and energy_z >= 0.9:
                conf = _clamp01(0.55 + 0.35 * intensity)
                raw_hits.append(
                    (
                        "game_action_burst",
                        idx,
                        conf,
                        intensity,
                        f"Sustained high-energy game action (intensity={intensity:.2f}, z={energy_z:.1f}).",
                    )
                )

    lookback = max(2, int(round(1.5 / step_seconds)))
    for idx in range(lookback, len(scored_points)):
        prev_peak = max(p.emotional_intensity for p in scored_points[idx - lookback : idx])
        curr = scored_points[idx]
        if prev_peak >= 0.65 and curr.emotional_intensity <= 0.10 and curr.rms_dbfs <= -46.0:
            raw_hits.append(
                (
                    "sudden_silence_tension",
                    idx,
                    0.65,
                    0.50,
                    f"Sudden quiet drop after intense peak ({prev_peak:.2f} -> {curr.emotional_intensity:.2f}).",
                )
            )

    events = _merge_event_spans(
        raw_windows=raw_hits,
        points=scored_points,
        step_seconds=step_seconds,
        track_index=audio_track_index,
        track_role=track_role,
        speaker_label=speaker_label,
        min_duration=cfg.min_event_duration_seconds,
        merge_gap=cfg.merge_event_gap_seconds,
    )
    return baseline, scored_points, events


def build_combined_timeline_and_merge_events(
    tracks: list[TrackAudioIntelligence],
    step_seconds: float,
) -> tuple[list[CombinedIntensityPoint], list[AcousticEvent]]:
    """Fuse multi-track voice + game intensity timelines and detect cross-track group reactions."""
    if not tracks:
        return [], []

    max_len = max((len(t.timeline) for t in tracks), default=0)
    voice_tracks = [t for t in tracks if t.analysis_mode == "voice"]
    game_tracks = [t for t in tracks if t.analysis_mode == "game"]
    mixed_tracks = [t for t in tracks if t.analysis_mode == "mixed"]

    combined: list[CombinedIntensityPoint] = []
    group_hit_windows: list[int] = []

    for idx in range(max_len):
        t_sec = round(idx * step_seconds, 4)
        v_vals = [t.timeline[idx].emotional_intensity for t in voice_tracks if idx < len(t.timeline)]
        g_vals = [t.timeline[idx].emotional_intensity for t in game_tracks if idx < len(t.timeline)]
        m_vals = [t.timeline[idx].emotional_intensity for t in mixed_tracks if idx < len(t.timeline)]

        v_int = max(v_vals) if v_vals else (max(m_vals) if m_vals else 0.0)
        g_int = max(g_vals) if g_vals else (max(m_vals) if m_vals else 0.0)

        if v_vals and g_vals:
            fused = _clamp01(0.60 * v_int + 0.40 * g_int + (0.15 if (v_int >= 0.55 and g_int >= 0.55) else 0.0))
        else:
            fused = _clamp01(max(v_int, g_int))

        combined.append(
            CombinedIntensityPoint(
                time_seconds=t_sec,
                voice_intensity=round(v_int, 4),
                game_intensity=round(g_int, 4),
                combined_intensity=fused,
            )
        )

        if len(v_vals) >= 2 and sum(1 for v in v_vals if v >= 0.60) >= 2:
            group_hit_windows.append(idx)

    merged_events: list[AcousticEvent] = []
    for t in tracks:
        merged_events.extend(t.events)

    if group_hit_windows:
        runs: list[list[int]] = [[group_hit_windows[0]]]
        for idx in group_hit_windows[1:]:
            if idx - runs[-1][-1] <= 2:
                runs[-1].append(idx)
            else:
                runs.append([idx])
        for run in runs:
            start_t = round(run[0] * step_seconds, 4)
            end_t = round((run[-1] + 1) * step_seconds, 4)
            peak_idx = max(run, key=lambda i: combined[i].voice_intensity)
            merged_events.append(
                AcousticEvent(
                    track_index=voice_tracks[0].audio_track_index,
                    track_role="multi_voice",
                    speaker_label="GROUP",
                    event_type="group_reaction",
                    start_seconds=start_t,
                    end_seconds=end_t,
                    peak_seconds=round((peak_idx + 0.5) * step_seconds, 4),
                    confidence=0.85,
                    intensity=combined[peak_idx].combined_intensity,
                    reason="Simultaneous high-intensity vocal reaction across multiple voice tracks.",
                )
            )

    merged_events.sort(key=lambda e: (e.start_seconds, -e.intensity))
    indexed = [
        ev.model_copy(update={"event_id": f"AE{i:04d}"})
        for i, ev in enumerate(merged_events, start=1)
    ]
    return combined, indexed
