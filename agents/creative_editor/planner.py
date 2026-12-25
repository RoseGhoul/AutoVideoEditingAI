"""Phase 10 Creative Visual Planner: punch-in zooms, freeze frames, contextual transitions, and Shorts reframing."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

from core.timeline_mapper import seconds_to_frame
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase4 import VisualIntelligenceManifest
from schemas.phase5 import EditingProfile
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase8 import VerifiedTranscriptReport
from schemas.phase9 import CreativePlacementManifest
from schemas.phase10 import (
    CreativePresetConfig,
    TransitionInstruction,
    VisualEffectInstruction,
)


def _find_clip_for_source_time(src_t: float, clips: list[EditDecisionClip]) -> EditDecisionClip | None:
    for c in clips:
        if c.source_start_seconds <= src_t <= c.source_end_seconds:
            return c
    return None


def _collect_forbidden_spans(
    visual: VisualIntelligenceManifest | None,
    profile: EditingProfile,
) -> list[tuple[float, float]]:
    forbidden = {c.lower() for c in profile.creative_taste.never_place_during}
    spans: list[tuple[float, float]] = []
    if visual is None:
        return spans
    for ev in visual.events:
        et = ev.event_type.lower()
        if ("cutscene" in et and "cutscene" in forbidden) or (
            "tutorial" in et and "tutorial_step" in forbidden
        ):
            spans.append((ev.start_seconds, ev.end_seconds))
    return spans


def plan_transitions(
    edm: EditDecisionManifest,
    preset: CreativePresetConfig,
) -> list[TransitionInstruction]:
    """Plan contextual transitions between adjacent clips (dip/dissolve ONLY across large time jumps!)."""
    clips = sorted(edm.clips, key=lambda c: c.order_index)
    if len(clips) < 2:
        return []

    transitions: list[TransitionInstruction] = []
    for idx in range(len(clips) - 1):
        c_from = clips[idx]
        c_to = clips[idx + 1]
        src_jump = max(0.0, c_to.source_start_seconds - c_from.source_end_seconds)
        out_t = round(c_to.output_start_seconds, 3)
        out_f = seconds_to_frame(out_t, edm.fps_num, edm.fps_den)

        if not preset.allow_transitions or preset.intensity_scale <= 0.0:
            t_type = "hard_cut"
            dur = 0.0
            reason = "Preset/intensity disables transitions; clean hard cut preserved."
        elif src_jump >= preset.dip_transition_min_source_gap_seconds:
            if preset.name == "clean_tutorial":
                t_type = "cross_dissolve"
                dur = preset.dip_transition_duration_seconds
                reason = f"Smooth cross-dissolve across {src_jump:.0f}s tutorial section jump."
            else:
                t_type = "dip_to_black"
                dur = preset.dip_transition_duration_seconds
                reason = f"Chapter dip-to-black across {src_jump:.0f}s time jump ({c_from.clip_id} -> {c_to.clip_id})."
        else:
            t_type = "hard_cut"
            dur = 0.0
            reason = f"Clean hard cut (source jump {src_jump:.1f}s < {preset.dip_transition_min_source_gap_seconds:.0f}s threshold)."

        transitions.append(
            TransitionInstruction(
                transition_id=f"TR{idx + 1:03d}",
                from_clip_id=c_from.clip_id,
                to_clip_id=c_to.clip_id,
                output_time_seconds=out_t,
                output_frame_offset=out_f,
                source_time_jump_seconds=round(src_jump, 2),
                transition_type=t_type,  # type: ignore[arg-type]
                duration_seconds=dur,
                reason=reason,
            )
        )
    return transitions


def plan_visual_effects(
    edm: EditDecisionManifest,
    profile: EditingProfile,
    preset: CreativePresetConfig,
    verified_report: VerifiedTranscriptReport | None = None,
    audio: AudioIntelligenceManifest | None = None,
    visual: VisualIntelligenceManifest | None = None,
    sfx_manifest: CreativePlacementManifest | None = None,
    fusion_templates: dict[str, str] | None = None,
) -> list[VisualEffectInstruction]:
    """Plan restrained, context-driven punch-in zooms, freeze frames, and Shorts 9:16 reframing."""
    clips = sorted(edm.clips, key=lambda c: c.order_index)
    if not clips or preset.intensity_scale <= 0.0:
        return []

    tpl_map = fusion_templates or {}
    effects: list[VisualEffectInstruction] = []
    forbidden_spans = _collect_forbidden_spans(visual, profile)

    def _in_forbidden(src_t: float) -> bool:
        return any(s <= src_t <= e for s, e in forbidden_spans)

    # 1. Vertical 9:16 reframing when using Shorts profile on 16:9 landscape footage
    if profile.name == "shorts" and edm.width > edm.height:
        scale_9_16 = round((edm.width / max(1, edm.height)) / (9.0 / 16.0), 3)
        for idx, clip in enumerate(clips, start=1):
            effects.append(
                VisualEffectInstruction(
                    effect_id=f"VFX_RF{idx:03d}",
                    effect_type="reframe_vertical",
                    clip_id=clip.clip_id,
                    output_start_seconds=clip.output_start_seconds,
                    output_end_seconds=clip.output_end_seconds,
                    output_start_frame=clip.output_start_frame,
                    output_end_frame=clip.output_end_frame,
                    zoom_factor=min(2.5, scale_9_16),
                    resolve_strategy="set_property",
                    intensity=1.0,
                    reason=f"Center-crop 9:16 vertical reframe for Shorts ({edm.width}x{edm.height}).",
                )
            )

    # 2. Collect high-impact creative beat candidates from VerifiedTranscriptReport + Phase 9 SFX + extreme screams
    # tuple: (out_t, src_t, clip, kind, intensity, reason)
    candidates: list[tuple[float, float, EditDecisionClip, str, float, str]] = []

    if verified_report is not None:
        for seg in verified_report.segments:
            if seg.was_dropped or not seg.sfx_eligible:
                continue
            if seg.intent not in ("shock_wtf", "funny_fail", "hype_clutch", "boss_panic"):
                continue
            src_t = seg.sfx_trigger_time if seg.sfx_trigger_time is not None else max(seg.start, seg.end - 0.15)
            if _in_forbidden(src_t):
                continue
            clip = _find_clip_for_source_time(src_t, clips)
            if clip is None:
                continue
            out_t = round(clip.output_start_seconds + (src_t - clip.source_start_seconds), 3)
            candidates.append(
                (out_t, src_t, clip, seg.intent, max(0.70, seg.sfx_intensity), f"Verified {seg.intent}: '{seg.verified_text[:60]}'")
            )

    if sfx_manifest is not None:
        for dec in sfx_manifest.decisions:
            if dec.action != "place":
                continue
            clip = next((c for c in clips if c.clip_id == dec.clip_id), None)
            if clip is None:
                continue
            src_t = clip.source_start_seconds + (dec.output_start_seconds - clip.output_start_seconds)
            if _in_forbidden(src_t):
                continue
            candidates.append(
                (dec.output_start_seconds, src_t, clip, "sfx_accent", min(0.92, dec.match_score), f"Sync with SFX '{dec.asset_title}'")
            )

    if audio is not None and not candidates:
        for ev in audio.merged_events:
            if ev.event_type == "scream" and ev.intensity >= 0.86 and not _in_forbidden(ev.peak_seconds):
                clip = _find_clip_for_source_time(ev.peak_seconds, clips)
                if clip is not None:
                    out_t = round(clip.output_start_seconds + (ev.peak_seconds - clip.source_start_seconds), 3)
                    candidates.append(
                        (out_t, ev.peak_seconds, clip, "boss_panic", ev.intensity, f"Extreme vocal peak ({ev.speaker_label})")
                    )

    candidates.sort(key=lambda c: (c[0], -c[4]))

    # 3. Schedule Punch-In Zooms & Rare Freeze Frames with strict cooldowns and per-minute budgets
    dur_minutes = max(0.1, edm.total_output_seconds / 60.0)
    max_zooms = (
        0
        if not preset.allow_zooms or preset.max_zooms_per_minute <= 0
        else max(1, int(math.ceil(dur_minutes * preset.max_zooms_per_minute)))
    )
    max_freezes = preset.max_freeze_frames_per_video if preset.allow_freeze_frames else 0

    zooms_used = 0
    freezes_used = 0
    last_fx_time: float = -999.0
    eff_idx = 1

    for out_t, _src_t, clip, kind, inten, reason in candidates:
        # Keep away from very start/end of clip so effects never look glitchy across cuts
        if out_t < clip.output_start_seconds + 0.4 or out_t > clip.output_end_seconds - 1.2:
            continue
        if (out_t - last_fx_time) < preset.zoom_cooldown_seconds:
            continue

        # Rare dramatic freeze frame on peak funny_fail or shock_wtf!
        if (
            freezes_used < max_freezes
            and kind in ("funny_fail", "shock_wtf")
            and inten >= 0.82
        ):
            f_start = round(out_t, 3)
            f_end = round(min(clip.output_end_seconds - 0.1, f_start + preset.freeze_duration_seconds), 3)
            if f_end - f_start >= 0.35:
                zf = round(min(preset.max_zoom_factor, 1.08), 3)
                effects.append(
                    VisualEffectInstruction(
                        effect_id=f"VFX{eff_idx:03d}",
                        effect_type="freeze_frame",
                        clip_id=clip.clip_id,
                        output_start_seconds=f_start,
                        output_end_seconds=f_end,
                        output_start_frame=seconds_to_frame(f_start, edm.fps_num, edm.fps_den),
                        output_end_frame=seconds_to_frame(f_end, edm.fps_num, edm.fps_den),
                        zoom_factor=zf,
                        desaturate_amount=round(0.45 * min(1.0, preset.intensity_scale), 2),
                        vignette_strength=0.35 if preset.allow_emphasis_vignette else 0.0,
                        fusion_template_path=tpl_map.get("freeze_emphasis"),
                        resolve_strategy="v2_still_overlay",
                        intensity=round(inten, 3),
                        reason=f"Dramatic freeze beat ({reason}).",
                    )
                )
                eff_idx += 1
                freezes_used += 1
                last_fx_time = f_end
                continue

        # Otherwise place a clean punch-in zoom
        if zooms_used < max_zooms:
            z_start = round(max(clip.output_start_seconds + 0.1, out_t - 0.15), 3)
            z_end = round(min(clip.output_end_seconds - 0.1, z_start + 1.8), 3)
            if z_end - z_start >= 0.6:
                zf = round(
                    1.0 + (preset.max_zoom_factor - 1.0) * max(0.55, min(1.0, inten)),
                    3,
                )
                effects.append(
                    VisualEffectInstruction(
                        effect_id=f"VFX{eff_idx:03d}",
                        effect_type="punch_zoom",
                        clip_id=clip.clip_id,
                        output_start_seconds=z_start,
                        output_end_seconds=z_end,
                        output_start_frame=seconds_to_frame(z_start, edm.fps_num, edm.fps_den),
                        output_end_frame=seconds_to_frame(z_end, edm.fps_num, edm.fps_den),
                        zoom_factor=zf,
                        vignette_strength=0.25 if preset.allow_emphasis_vignette else 0.0,
                        fusion_template_path=tpl_map.get("punch_zoom"),
                        resolve_strategy="set_property",
                        intensity=round(inten, 3),
                        reason=f"Punch-in zoom {zf:.2f}x ({reason}).",
                    )
                )
                eff_idx += 1
                zooms_used += 1
                last_fx_time = z_end

    return effects


def extract_freeze_frame_stills(
    edm: EditDecisionManifest,
    effects: list[VisualEffectInstruction],
    ffmpeg_exe: Path,
    stills_dir: Path,
) -> list[VisualEffectInstruction]:
    """Extract non-destructive PNG stills for every planned freeze_frame so Resolve V2 overlays work cleanly."""
    freeze_fx = [e for e in effects if e.effect_type == "freeze_frame"]
    if not freeze_fx:
        return effects

    stills_dir.mkdir(parents=True, exist_ok=True)
    source = Path(edm.working_video_path).resolve()
    clip_by_id = {c.clip_id: c for c in edm.clips}
    updated: list[VisualEffectInstruction] = []

    for fx in effects:
        if fx.effect_type != "freeze_frame":
            updated.append(fx)
            continue
        clip = clip_by_id.get(fx.clip_id)
        if clip is None or not source.is_file():
            updated.append(fx)
            continue
        src_t = clip.source_start_seconds + (fx.output_start_seconds - clip.output_start_seconds)
        out_png = stills_dir / f"{fx.effect_id}_freeze.png"
        vf = (
            f"eq=saturation={max(0.1, 1.0 - fx.desaturate_amount):.2f}:contrast=1.08,"
            f"scale=iw*{fx.zoom_factor:.3f}:ih*{fx.zoom_factor:.3f},crop=iw/{fx.zoom_factor:.3f}:ih/{fx.zoom_factor:.3f}"
        )
        cmd = [
            str(ffmpeg_exe), "-y", "-v", "error",
            "-ss", f"{src_t:.3f}",
            "-i", str(source),
            "-frames:v", "1",
            "-vf", vf,
            str(out_png),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_png.is_file():
            updated.append(fx.model_copy(update={"freeze_still_path": str(out_png.resolve())}))
        else:
            updated.append(fx)

    return updated
