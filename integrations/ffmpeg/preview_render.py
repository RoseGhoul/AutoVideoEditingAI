"""Non-destructive FFmpeg preview renderer for Phase 7–10 outputs (cuts + zooms/freeze/dips + subtitles + SFX + mastered audio)."""

from __future__ import annotations

import logging
import math
import subprocess
import wave
from pathlib import Path

import numpy as np

from schemas.phase7 import EditDecisionManifest
from schemas.phase9 import CreativePlacementDecision
from schemas.phase10 import CreativeEditManifest

logger = logging.getLogger("ave.ffmpeg.render")


def compute_sfx_gain_db(
    wav_path: Path,
    target_rms_dbfs: float = -11.5,
    max_peak_dbfs: float = -1.5,
    min_gain_db: float = 0.0,
    max_gain_db: float = 16.0,
) -> float:
    """Measure an SFX WAV's active RMS and peak to compute a punchy, non-clipping loudness gain in dB."""
    if wav_path.suffix.lower() != ".wav" or not wav_path.is_file():
        return 4.0
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(min(n_frames, wf.getframerate() * 15))
        if sampwidth != 2 or not raw:
            return 4.0
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(arr)))
        if peak < 1e-5:
            return 0.0
        peak_db = 20.0 * math.log10(peak)
        abs_sorted = np.sort(np.abs(arr))
        active = abs_sorted[len(abs_sorted) // 2 :]
        rms = float(np.sqrt(np.mean(active ** 2))) if active.size else peak * 0.3
        rms_db = 20.0 * math.log10(max(1e-5, rms))

        desired_gain = target_rms_dbfs - rms_db
        headroom_cap = max_peak_dbfs - peak_db
        gain_db = min(desired_gain, headroom_cap)
        return round(max(min_gain_db, min(max_gain_db, gain_db)), 2)
    except Exception:
        return 4.0


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a Windows path for FFmpeg's `ass`/`subtitles` filter syntax."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    return s


def render_edited_preview_mp4(
    edm: EditDecisionManifest,
    output_mp4: Path,
    ffmpeg_exe: Path,
    sfx_placements: list[CreativePlacementDecision] | None = None,
    ass_subtitle_path: Path | None = None,
    creative_manifest: CreativeEditManifest | None = None,
    sfx_volume: float = 1.0,
    use_nvenc: bool = True,
) -> Path:
    """Render a directly playable edited MP4 preview from a validated EDM without touching raw footage.

    Supports full Phase 7–10 stack: frame-accurate clips, Phase 10 freeze-frame overlays & chapter
    dip-to-black transitions, Phase 8 styled `.ass` subtitles, Phase 9 normalized SFX with auto-ducking,
    and Phase 10 voice/game loudness balancing + optional background music bed.
    """
    if not edm.clips:
        raise ValueError("Cannot render preview from an empty EditDecisionManifest.")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    source = Path(edm.working_video_path).resolve()

    active_tracks = [tr for tr in edm.audio_tracks if tr.enabled_on_timeline]
    if not active_tracks:
        active_audio_entries = [(0, "full_mix")]
    else:
        active_audio_entries = [(tr.track_index - 1, (tr.role or "").lower()) for tr in active_tracks]

    valid_sfx = [
        p
        for p in (sfx_placements or [])
        if p.action == "place" and p.asset_file_path and Path(p.asset_file_path).is_file()
    ]
    valid_freezes = [
        fx
        for fx in (creative_manifest.visual_effects if creative_manifest else [])
        if fx.effect_type == "freeze_frame" and fx.freeze_still_path and Path(fx.freeze_still_path).is_file()
    ]
    music_path = (
        Path(creative_manifest.audio_mix.music_asset_path)
        if (creative_manifest and creative_manifest.audio_mix.music_asset_path and Path(creative_manifest.audio_mix.music_asset_path).is_file())
        else None
    )

    cmd: list[str] = [str(ffmpeg_exe), "-y", "-v", "error", "-i", str(source)]
    next_input_idx = 1

    sfx_input_indices: list[tuple[int, CreativePlacementDecision]] = []
    for sfx in valid_sfx:
        cmd.extend(["-i", str(Path(sfx.asset_file_path).resolve())])  # type: ignore[arg-type]
        sfx_input_indices.append((next_input_idx, sfx))
        next_input_idx += 1

    freeze_input_indices: list[tuple[int, object]] = []
    for fx in valid_freezes:
        cmd.extend(["-loop", "1", "-i", str(Path(fx.freeze_still_path).resolve())])  # type: ignore[arg-type]
        freeze_input_indices.append((next_input_idx, fx))
        next_input_idx += 1

    music_input_idx: int | None = None
    if music_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path.resolve())])
        music_input_idx = next_input_idx
        next_input_idx += 1

    fc_parts: list[str] = []
    concat_inputs: list[str] = []

    # Map chapter dip transitions per clip boundary
    dip_out_by_clip: dict[str, float] = {}
    dip_in_by_clip: dict[str, float] = {}
    if creative_manifest is not None:
        for tr in creative_manifest.transitions:
            if tr.transition_type == "dip_to_black" and tr.duration_seconds > 0:
                half = round(tr.duration_seconds * 0.5, 3)
                dip_out_by_clip[tr.from_clip_id] = half
                dip_in_by_clip[tr.to_clip_id] = half

    voice_gain_db = creative_manifest.audio_mix.voice_gain_db if creative_manifest else 0.0
    game_gain_db = creative_manifest.audio_mix.game_gain_db if creative_manifest else 0.0

    for idx, clip in enumerate(edm.clips):
        s_t = f"{clip.source_start_seconds:.4f}"
        e_t = f"{clip.source_end_seconds:.4f}"
        clip_dur = max(0.2, clip.source_end_seconds - clip.source_start_seconds)

        v_chain = f"[0:v]trim=start={s_t}:end={e_t},setpts=PTS-STARTPTS"
        if clip.clip_id in dip_in_by_clip:
            v_chain += f",fade=t=in:st=0:d={dip_in_by_clip[clip.clip_id]:.3f}"
        if clip.clip_id in dip_out_by_clip:
            fade_st = max(0.0, clip_dur - dip_out_by_clip[clip.clip_id])
            v_chain += f",fade=t=out:st={fade_st:.3f}:d={dip_out_by_clip[clip.clip_id]:.3f}"
        fc_parts.append(f"{v_chain}[v{idx}]")

        if len(active_audio_entries) == 1:
            ai, role = active_audio_entries[0]
            g_db = voice_gain_db if role in ("mic", "discord_voice") else (game_gain_db if role == "game_audio" else 0.0)
            vol_part = f",volume={g_db:+.2f}dB" if abs(g_db) >= 0.3 else ""
            fc_parts.append(
                f"[0:a:{ai}]atrim=start={s_t}:end={e_t},asetpts=PTS-STARTPTS{vol_part}[a{idx}]"
            )
        else:
            mix_in = []
            for j, (ai, role) in enumerate(active_audio_entries):
                g_db = voice_gain_db if role in ("mic", "discord_voice") else (game_gain_db if role == "game_audio" else 0.0)
                vol_part = f",volume={g_db:+.2f}dB" if abs(g_db) >= 0.3 else ""
                fc_parts.append(
                    f"[0:a:{ai}]atrim=start={s_t}:end={e_t},asetpts=PTS-STARTPTS{vol_part}[a{idx}_{j}]"
                )
                mix_in.append(f"[a{idx}_{j}]")
            fc_parts.append(
                f"{''.join(mix_in)}amix=inputs={len(mix_in)}:duration=longest:normalize=0[a{idx}]"
            )
        concat_inputs.append(f"[v{idx}][a{idx}]")

    n_clips = len(edm.clips)
    fc_parts.append(
        f"{''.join(concat_inputs)}concat=n={n_clips}:v=1:a=1[vcat][acat]"
    )

    v_label = "[vcat]"

    # Apply Phase 10 freeze-frame still overlays cleanly over the video bus (BEFORE subtitles so captions stay legible!)
    for f_i, (in_idx, fx) in enumerate(freeze_input_indices):
        out_v = f"[vfz{f_i}]"
        s_f = fx.output_start_seconds  # type: ignore[attr-defined]
        e_f = fx.output_end_seconds  # type: ignore[attr-defined]
        fc_parts.append(
            f"{v_label}[{in_idx}:v]overlay=0:0:shortest=1:enable='between(t,{s_f:.3f},{e_f:.3f})'{out_v}"
        )
        v_label = out_v

    if ass_subtitle_path is not None and ass_subtitle_path.is_file():
        escaped = _escape_ffmpeg_filter_path(ass_subtitle_path)
        fc_parts.append(f"{v_label}ass='{escaped}'[vsub]")
        v_label = "[vsub]"

    # Audio mixing bus: optional background music bed + auto-ducking + loudness-boosted SFX + master limiter
    a_label = "[acat]"
    extra_audio_labels: list[str] = []

    if music_input_idx is not None and creative_manifest is not None:
        m_gain = creative_manifest.audio_mix.music_gain_db
        m_duck_wins = [w for w in creative_manifest.audio_mix.duck_windows if w.target_bus in ("music", "both")][:45]
        m_chain = f"[{music_input_idx}:a]atrim=start=0:end={edm.total_output_seconds:.3f},aresample=48000,aformat=channel_layouts=stereo,volume={m_gain:+.2f}dB"
        if m_duck_wins:
            m_clauses = "+".join(f"between(t,{w.start_seconds:.3f},{w.end_seconds:.3f})" for w in m_duck_wins)
            m_duck_lin = round(10.0 ** (creative_manifest.audio_mix.speech_music_duck_db / 20.0), 3)
            m_chain += f",volume=volume='if({m_clauses},{m_duck_lin},1.0)':eval=frame"
        fc_parts.append(f"{m_chain}[amusic]")
        extra_audio_labels.append("[amusic]")

    if sfx_input_indices:
        duck_clauses = [
            f"between(t,{max(0.0, sfx.output_start_seconds - 0.04):.3f},{max(sfx.output_start_seconds + 0.35, sfx.output_end_seconds + 0.05):.3f})"
            for _, sfx in sfx_input_indices
        ]
        duck_expr = "+".join(duck_clauses)
        fc_parts.append(
            f"[acat]volume=volume='if({duck_expr},0.53,1.0)':eval=frame[acat_duck]"
        )
        base_a = "[acat_duck]"

        base_user_db = 20.0 * math.log10(max(0.1, sfx_volume))
        for s_idx, sfx in sfx_input_indices:
            delay_ms = max(0, int(round(sfx.output_start_seconds * 1000)))
            norm_db = compute_sfx_gain_db(Path(sfx.asset_file_path))  # type: ignore[arg-type]
            total_db = round(norm_db + base_user_db, 2)
            fc_parts.append(
                f"[{s_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={total_db:+.2f}dB,adelay={delay_ms}|{delay_ms}[sfx{s_idx}]"
            )
            extra_audio_labels.append(f"[sfx{s_idx}]")
    else:
        base_a = "[acat]"

    if extra_audio_labels:
        all_a = f"{base_a}{''.join(extra_audio_labels)}"
        fc_parts.append(
            f"{all_a}amix=inputs={1 + len(extra_audio_labels)}:duration=first:normalize=0,"
            f"alimiter=limit=0.95:attack=5:release=50[amix_out]"
        )
        a_label = "[amix_out]"
    elif creative_manifest is not None:
        fc_parts.append("[acat]alimiter=limit=0.95:attack=5:release=50[amix_out]")
        a_label = "[amix_out]"

    filter_complex = ";".join(fc_parts)

    filter_script: Path | None = None
    if len(filter_complex) < 24000:
        filter_args = ["-filter_complex", filter_complex]
    else:
        filter_script = output_mp4.with_suffix(".filter_complex.txt")
        filter_script.write_text(filter_complex, encoding="utf-8")
        filter_args = ["-/filter_complex", str(filter_script)]

    def _run(vcodec_args: list[str]) -> subprocess.CompletedProcess[str]:
        full_cmd = [
            *cmd,
            *filter_args,
            "-map",
            v_label,
            "-map",
            a_label,
            *vcodec_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
        return subprocess.run(full_cmd, capture_output=True, text=True, check=False)

    try:
        if use_nvenc:
            proc = _run(["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-pix_fmt", "yuv420p"])
            if proc.returncode != 0:
                logger.warning("NVENC preview render failed (%s); falling back to libx264.", proc.stderr[:200])
                proc = _run(["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"])
        else:
            proc = _run(["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"])

        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg preview render failed (code {proc.returncode}): {proc.stderr[:500]}")
    finally:
        if filter_script is not None and filter_script.is_file():
            try:
                filter_script.unlink()
            except OSError:
                pass

    return output_mp4
