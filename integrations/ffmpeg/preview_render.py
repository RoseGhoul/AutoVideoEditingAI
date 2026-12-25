"""Non-destructive FFmpeg preview renderer for Phase 7-9 outputs (cuts + SFX mix + optional subtitles)."""

from __future__ import annotations

import logging
import math
import subprocess
import wave
from pathlib import Path

import numpy as np

from schemas.phase7 import EditDecisionManifest
from schemas.phase9 import CreativePlacementDecision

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
        # Measure active RMS over the loudest 50% of samples so silence tails don't over-boost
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
    sfx_volume: float = 1.0,
    use_nvenc: bool = True,
) -> Path:
    """Render a directly playable edited MP4 preview from a validated EDM without touching raw footage.

    Concatenates all kept clips frame-accurately, mixes active audio tracks (muting redundant/silent
    tracks automatically), overlays Phase 9 SFX at exact output timestamps, and optionally burns in
    styled Phase 8 `.ass` subtitles.
    """
    if not edm.clips:
        raise ValueError("Cannot render preview from an empty EditDecisionManifest.")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    source = Path(edm.working_video_path).resolve()

    # Determine active 0-based audio stream indices inside `source`
    active_audio_zero_based = [
        tr.track_index - 1
        for tr in edm.audio_tracks
        if tr.enabled_on_timeline
    ]
    if not active_audio_zero_based:
        active_audio_zero_based = [0]

    valid_sfx = [
        p
        for p in (sfx_placements or [])
        if p.action == "place" and p.asset_file_path and Path(p.asset_file_path).is_file()
    ]

    cmd: list[str] = [str(ffmpeg_exe), "-y", "-v", "error", "-i", str(source)]
    for sfx in valid_sfx:
        cmd.extend(["-i", str(Path(sfx.asset_file_path).resolve())])

    fc_parts: list[str] = []
    concat_inputs: list[str] = []

    for idx, clip in enumerate(edm.clips):
        s_t = f"{clip.source_start_seconds:.4f}"
        e_t = f"{clip.source_end_seconds:.4f}"
        fc_parts.append(
            f"[0:v]trim=start={s_t}:end={e_t},setpts=PTS-STARTPTS[v{idx}]"
        )
        if len(active_audio_zero_based) == 1:
            ai = active_audio_zero_based[0]
            fc_parts.append(
                f"[0:a:{ai}]atrim=start={s_t}:end={e_t},asetpts=PTS-STARTPTS[a{idx}]"
            )
        else:
            mix_in = []
            for j, ai in enumerate(active_audio_zero_based):
                fc_parts.append(
                    f"[0:a:{ai}]atrim=start={s_t}:end={e_t},asetpts=PTS-STARTPTS[a{idx}_{j}]"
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
    if ass_subtitle_path is not None and ass_subtitle_path.is_file():
        escaped = _escape_ffmpeg_filter_path(ass_subtitle_path)
        fc_parts.append(f"[vcat]ass='{escaped}'[vsub]")
        v_label = "[vsub]"

    a_label = "[acat]"
    if valid_sfx:
        # Auto-duck the background audio mix by -5.5 dB during each SFX window so SFX punch clearly
        # through loud boss music while keeping voice/game balanced and clip-free.
        duck_clauses = [
            f"between(t,{max(0.0, sfx.output_start_seconds - 0.04):.3f},{max(sfx.output_start_seconds + 0.35, sfx.output_end_seconds + 0.05):.3f})"
            for sfx in valid_sfx
        ]
        duck_expr = "+".join(duck_clauses)
        fc_parts.append(
            f"[acat]volume=volume='if({duck_expr},0.53,1.0)':eval=frame[acat_duck]"
        )

        sfx_labels: list[str] = []
        base_user_db = 20.0 * math.log10(max(0.1, sfx_volume))
        for s_idx, sfx in enumerate(valid_sfx, start=1):
            delay_ms = max(0, int(round(sfx.output_start_seconds * 1000)))
            norm_db = compute_sfx_gain_db(Path(sfx.asset_file_path))  # type: ignore[arg-type]
            total_db = round(norm_db + base_user_db, 2)
            fc_parts.append(
                f"[{s_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={total_db:+.2f}dB,adelay={delay_ms}|{delay_ms}[sfx{s_idx}]"
            )
            sfx_labels.append(f"[sfx{s_idx}]")
        all_a = f"[acat_duck]{''.join(sfx_labels)}"
        fc_parts.append(
            f"{all_a}amix=inputs={1 + len(sfx_labels)}:duration=first:normalize=0,"
            f"alimiter=limit=0.95:attack=5:release=50[amix_out]"
        )
        a_label = "[amix_out]"

    filter_complex = ";".join(fc_parts)

    # Pass inline `-filter_complex` when compact (works across all FFmpeg versions 4-9);
    # use FFmpeg 9's `-/filter_complex <file>` only for massive graphs > 24 KB.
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
