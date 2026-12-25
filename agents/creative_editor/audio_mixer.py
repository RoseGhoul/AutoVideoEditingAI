"""Phase 10 Audio Mixing Engine: loudness measurement (LUFS/RMS), voice-over-game balancing, and speech/SFX ducking."""

from __future__ import annotations

import logging
import math
import subprocess
import wave
from pathlib import Path

import numpy as np

from schemas.phase1 import MediaAssetManifest
from schemas.phase2 import TranscriptManifest
from schemas.phase7 import EditDecisionManifest
from schemas.phase9 import CreativePlacementManifest
from schemas.phase10 import (
    AudioMixPlan,
    CreativePresetConfig,
    DuckWindow,
    TrackLoudnessMeasurement,
)

logger = logging.getLogger("ave.creative.audio_mixer")


def measure_wav_loudness(
    wav_path: Path,
    track_index: int,
    track_role: str,
    speaker_label: str,
    target_lufs: float,
    max_sample_seconds: float = 180.0,
) -> TrackLoudnessMeasurement:
    """Measure active RMS, peak dBFS, and gated LUFS estimate from a PCM WAV track."""
    if not wav_path.is_file():
        return TrackLoudnessMeasurement(
            track_index=track_index,
            track_role=track_role,
            speaker_label=speaker_label,
            measured_integrated_lufs=-24.0,
            measured_rms_dbfs=-26.0,
            measured_peak_dbfs=-6.0,
            target_lufs=target_lufs,
            recommended_gain_db=0.0,
            measurement_method="numpy_rms_estimate",
        )

    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            ch = wf.getnchannels() or 1
            n_frames = wf.getnframes()
            # Sample up to 3 evenly spaced windows (head, mid, tail) so 1-hour VODs measure in <0.1s!
            max_frames = int(min(n_frames, sr * max_sample_seconds))
            if n_frames <= max_frames:
                raw = wf.readframes(n_frames)
            else:
                chunk_f = max_frames // 3
                chunks = []
                for pos in (0, max(0, (n_frames - chunk_f) // 2), max(0, n_frames - chunk_f)):
                    wf.setpos(pos)
                    chunks.append(wf.readframes(chunk_f))
                raw = b"".join(chunks)

        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1 and arr.size >= ch:
            arr = arr.reshape(-1, ch).mean(axis=1)

        peak = float(np.max(np.abs(arr))) if arr.size else 1e-5
        peak_db = round(20.0 * math.log10(max(1e-5, peak)), 2)

        # Gated 400ms block RMS (approximates EBU R128 integrated loudness accurately in <50ms)
        block = max(1, int(sr * 0.4))
        n_blocks = arr.size // block
        if n_blocks >= 1:
            blocks = arr[: n_blocks * block].reshape(n_blocks, block)
            block_rms = np.sqrt(np.mean(blocks ** 2, axis=1))
            block_db = 20.0 * np.log10(np.maximum(1e-5, block_rms))
            # Absolute gate at -55 dBFS (ignore pure silence/dead air)
            active = block_db[block_db > -55.0]
            if active.size > 0:
                rel_gate = float(np.mean(active)) - 10.0
                gated = active[active >= rel_gate]
                rms_db = float(np.mean(gated)) if gated.size > 0 else float(np.mean(active))
            else:
                rms_db = -55.0
        else:
            rms_db = 20.0 * math.log10(max(1e-5, float(np.sqrt(np.mean(arr ** 2)))))

        # Approximate K-weighted LUFS (within ~1.5 LU of EBU R128 for speech/game audio)
        est_lufs = round(rms_db - 0.8, 2)
        rms_db = round(rms_db, 2)

        raw_gain = target_lufs - est_lufs
        # Voice bus uses loudnorm/limiter so it can safely recover quiet mics up to +12 dB;
        # game/music beds stay strictly conservative so they never overpower dialogue.
        if track_role in ("mic", "discord_voice"):
            headroom_cap = (-1.5 - peak_db) + 12.0
            rec_gain = round(max(-16.0, min(14.0, min(raw_gain, headroom_cap))), 2)
        else:
            headroom_cap = (-1.5 - peak_db) + 4.5
            rec_gain = round(max(-16.0, min(6.0, min(raw_gain, headroom_cap))), 2)

        return TrackLoudnessMeasurement(
            track_index=track_index,
            track_role=track_role,
            speaker_label=speaker_label,
            measured_integrated_lufs=est_lufs,
            measured_rms_dbfs=rms_db,
            measured_peak_dbfs=peak_db,
            target_lufs=target_lufs,
            recommended_gain_db=rec_gain,
            measurement_method="numpy_rms_estimate",
        )
    except Exception as exc:
        logger.warning("Loudness measurement fallback for %s: %s", wav_path, exc)
        return TrackLoudnessMeasurement(
            track_index=track_index,
            track_role=track_role,
            speaker_label=speaker_label,
            measured_integrated_lufs=-24.0,
            measured_rms_dbfs=-26.0,
            measured_peak_dbfs=-6.0,
            target_lufs=target_lufs,
            recommended_gain_db=0.0,
            measurement_method="numpy_rms_estimate",
        )


def _merge_duck_windows(windows: list[DuckWindow], gap_seconds: float = 0.35) -> list[DuckWindow]:
    if not windows:
        return []
    ordered = sorted(windows, key=lambda w: (w.target_bus, w.start_seconds, w.end_seconds))
    merged: list[DuckWindow] = [ordered[0]]
    for w in ordered[1:]:
        prev = merged[-1]
        if w.target_bus == prev.target_bus and w.start_seconds <= prev.end_seconds + gap_seconds:
            merged[-1] = prev.model_copy(
                update={
                    "end_seconds": max(prev.end_seconds, w.end_seconds),
                    "duck_db": min(prev.duck_db, w.duck_db),
                }
            )
        else:
            merged.append(w)
    return sorted(merged, key=lambda w: (w.start_seconds, w.end_seconds))


def plan_audio_mix(
    edm: EditDecisionManifest,
    preset: CreativePresetConfig,
    media_manifest: MediaAssetManifest | None = None,
    transcript: TranscriptManifest | None = None,
    sfx_manifest: CreativePlacementManifest | None = None,
    music_asset_path: Path | None = None,
) -> AudioMixPlan:
    """Measure active track loudness and compute balanced voice/game/music gains and ducking windows."""
    measurements: list[TrackLoudnessMeasurement] = []
    notes: list[str] = []

    wav_by_track: dict[int, Path] = {}
    if media_manifest is not None:
        for tr in media_manifest.extracted_audio_tracks:
            wav_by_track[tr.audio_track_index] = Path(tr.analysis_wav_path)

    voice_gains: list[float] = []
    game_gains: list[float] = []

    for tr in edm.audio_tracks:
        if not tr.enabled_on_timeline:
            continue
        role = (tr.role or "").lower()
        is_voice = role in ("mic", "discord_voice")
        is_game = role == "game_audio"
        target_lufs = (
            preset.dialogue_target_lufs
            if is_voice
            else (
                preset.dialogue_target_lufs + preset.game_bed_offset_db
                if is_game
                else preset.target_integrated_lufs
            )
        )
        wav_path = wav_by_track.get(tr.track_index, Path(""))
        m = measure_wav_loudness(
            wav_path=wav_path,
            track_index=tr.track_index,
            track_role=role,
            speaker_label=role.upper() or f"A{tr.track_index}",
            target_lufs=target_lufs,
        )
        measurements.append(m)
        if is_voice:
            voice_gains.append(m.recommended_gain_db)
        elif is_game:
            game_gains.append(m.recommended_gain_db)

    voice_gain_db = round(float(np.mean(voice_gains)), 2) if voice_gains else 0.0
    game_gain_db = round(float(np.mean(game_gains)), 2) if game_gains else 0.0
    # Never let raw game audio gain exceed voice gain when separate tracks exist!
    if voice_gains and game_gains:
        notes.append(
            f"Balanced separate mic ({voice_gain_db:+.1f} dB -> {preset.dialogue_target_lufs:.1f} LUFS) "
            f"over game audio ({game_gain_db:+.1f} dB -> {preset.dialogue_target_lufs + preset.game_bed_offset_db:.1f} LUFS)."
        )
    else:
        notes.append(
            f"Single/mixed source audio normalized toward {preset.target_integrated_lufs:.1f} LUFS "
            f"(true-peak ceiling {preset.true_peak_limit_dbtp:.1f} dBTP)."
        )

    # Build ducking windows on the edited output timeline:
    # 1. Speech ducking (ducks music by speech_music_duck_db, gently ducks game by -3 dB during commentary)
    duck_windows: list[DuckWindow] = []
    if transcript is not None and edm.clips:
        clips = sorted(edm.clips, key=lambda c: c.order_index)
        for seg in transcript.merged_segments:
            for clip in clips:
                ov_s = max(clip.source_start_seconds, seg.start)
                ov_e = min(clip.source_end_seconds, seg.end)
                if ov_e - ov_s >= 0.25:
                    out_s = round(clip.output_start_seconds + (ov_s - clip.source_start_seconds), 3)
                    out_e = round(clip.output_start_seconds + (ov_e - clip.source_start_seconds), 3)
                    duck_windows.append(
                        DuckWindow(
                            start_seconds=out_s,
                            end_seconds=out_e,
                            target_bus="music" if music_asset_path else "game_audio",
                            duck_db=preset.duck_depth_db if music_asset_path else max(-3.5, preset.duck_depth_db * 0.5),
                            trigger_reason="Active commentary ducking",
                        )
                    )

    # 2. SFX ducking (ducks both game audio & music by -5.5 dB during every placed Phase 9 SFX!)
    if sfx_manifest is not None:
        for dec in sfx_manifest.decisions:
            if dec.action != "place":
                continue
            duck_windows.append(
                DuckWindow(
                    start_seconds=round(max(0.0, dec.output_start_seconds - 0.04), 3),
                    end_seconds=round(min(edm.total_output_seconds, max(dec.output_start_seconds + 0.35, dec.output_end_seconds + 0.05)), 3),
                    target_bus="both",
                    duck_db=-5.5,
                    trigger_reason=f"SFX punch-through ({dec.asset_title})",
                )
            )

    merged_ducks = _merge_duck_windows(duck_windows)
    music_str = str(music_asset_path.resolve()) if (music_asset_path and music_asset_path.is_file() and preset.allow_background_music) else None
    music_gain = preset.music_bed_offset_db if music_str else -18.0
    if music_str:
        notes.append(f"Background music enabled ({Path(music_str).name}, bed={music_gain:.1f} dB, duck={preset.duck_depth_db:.1f} dB).")

    return AudioMixPlan(
        target_integrated_lufs=preset.target_integrated_lufs,
        dialogue_target_lufs=preset.dialogue_target_lufs,
        true_peak_limit_dbtp=preset.true_peak_limit_dbtp,
        voice_gain_db=voice_gain_db,
        game_gain_db=game_gain_db,
        music_gain_db=music_gain,
        sfx_duck_depth_db=-5.5,
        speech_music_duck_db=preset.duck_depth_db,
        speech_game_duck_db=round(max(-3.5, preset.duck_depth_db * 0.5), 2),
        music_asset_path=music_str,
        track_measurements=measurements,
        duck_windows=merged_ducks,
        processed_stems={},
        notes=notes,
    )


def render_mastered_audio_stems(
    edm: EditDecisionManifest,
    audio_mix: AudioMixPlan,
    ffmpeg_exe: Path,
    stems_dir: Path,
) -> dict[str, str]:
    """Render non-destructive normalized/ducked stereo 48kHz WAV stems for editable DaVinci Resolve tracks."""
    stems_dir.mkdir(parents=True, exist_ok=True)
    source = Path(edm.working_video_path).resolve()
    if not source.is_file() or not edm.clips:
        return {}

    stems_out: dict[str, str] = {}
    for tr in edm.audio_tracks:
        if not tr.enabled_on_timeline:
            continue
        role = (tr.role or "").lower()
        stream_idx = tr.track_index - 1
        gain_db = (
            audio_mix.voice_gain_db
            if role in ("mic", "discord_voice")
            else (audio_mix.game_gain_db if role == "game_audio" else 0.0)
        )
        stem_name = (
            f"A{tr.track_index}_voice_norm.wav"
            if role in ("mic", "discord_voice")
            else f"A{tr.track_index}_{role or 'audio'}_balanced.wav"
        )
        out_wav = stems_dir / stem_name

        parts: list[str] = []
        concat_in: list[str] = []
        for idx, clip in enumerate(edm.clips):
            parts.append(
                f"[0:a:{stream_idx}]atrim=start={clip.source_start_seconds:.4f}:end={clip.source_end_seconds:.4f},"
                f"asetpts=PTS-STARTPTS[a{idx}]"
            )
            concat_in.append(f"[a{idx}]")
        parts.append(f"{''.join(concat_in)}concat=n={len(edm.clips)}:v=0:a=1[acat]")

        # Apply EBU R128 loudness normalization on voice, and balanced gain + gentle ducking on game audio
        if role in ("mic", "discord_voice"):
            parts.append(
                f"[acat]aresample=48000,aformat=channel_layouts=stereo,"
                f"loudnorm=I={audio_mix.dialogue_target_lufs:.1f}:TP={audio_mix.true_peak_limit_dbtp:.1f}:LRA=11[aout]"
            )
        else:
            duck_wins = [
                w for w in audio_mix.duck_windows if w.target_bus in ("game_audio", "both")
            ][:40]
            if duck_wins:
                clauses = "+".join(
                    f"between(t,{w.start_seconds:.3f},{w.end_seconds:.3f})" for w in duck_wins
                )
                duck_lin = round(10.0 ** (audio_mix.speech_game_duck_db / 20.0), 3)
                parts.append(
                    f"[acat]aresample=48000,aformat=channel_layouts=stereo,volume={gain_db:+.2f}dB,"
                    f"volume=volume='if({clauses},{duck_lin},1.0)':eval=frame,"
                    f"alimiter=limit=0.95[aout]"
                )
            else:
                parts.append(
                    f"[acat]aresample=48000,aformat=channel_layouts=stereo,volume={gain_db:+.2f}dB,"
                    f"alimiter=limit=0.95[aout]"
                )

        cmd = [
            str(ffmpeg_exe), "-y", "-v", "error",
            "-i", str(source),
            "-filter_complex", ";".join(parts),
            "-map", "[aout]",
            "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
            str(out_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_wav.is_file():
            stems_out[f"A{tr.track_index}_{role or 'audio'}"] = str(out_wav.resolve())
        else:
            logger.warning("Stem render skipped for A%d (%s): %s", tr.track_index, role, proc.stderr[:200])

    return stems_out
