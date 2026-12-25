"""Bounded self-correction engine for Phase 11 Quality Assurance."""

from __future__ import annotations

from agents.quality_auditor.auditor import audit_edit_package, compute_quality_score
from agents.subtitle_designer.remapper import (
    build_subtitle_cues,
    remap_transcript_to_edm,
    verify_subtitle_sync,
)
from agents.subtitle_designer.styles import get_subtitle_style
from core.timeline_mapper import frame_to_seconds, seconds_to_frame
from schemas.phase2 import TranscriptManifest
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase5 import EditingProfile
from schemas.phase6 import EditorialPlanManifest
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase8 import SubtitleManifest, VerifiedTranscriptReport
from schemas.phase9 import CreativePlacementManifest
from schemas.phase10 import CreativeEditManifest, CreativePresetConfig
from schemas.phase11 import (
    AuditFinding,
    AuditIterationSummary,
    CorrectiveAction,
    HumanReviewItem,
)


def _rebuild_edm_output_coordinates(edm: EditDecisionManifest, clips: list[EditDecisionClip]) -> EditDecisionManifest:
    """Recompute contiguous 0-based output frame/second coordinates after extending or removing clips."""
    fps_n, fps_d = edm.fps_num, edm.fps_den
    rebuilt: list[EditDecisionClip] = []
    cursor_frame = 0

    for idx, c in enumerate(sorted(clips, key=lambda x: (x.source_start_frame, x.order_index)), start=1):
        dur_frames = max(1, c.source_end_frame - c.source_start_frame)
        out_s_f = cursor_frame
        out_e_f = cursor_frame + dur_frames
        rebuilt.append(
            c.model_copy(
                update={
                    "order_index": idx,
                    "source_start_seconds": round(frame_to_seconds(c.source_start_frame, fps_n, fps_d), 4),
                    "source_end_seconds": round(frame_to_seconds(c.source_end_frame, fps_n, fps_d), 4),
                    "output_start_frame": out_s_f,
                    "output_end_frame": out_e_f,
                    "output_start_seconds": round(frame_to_seconds(out_s_f, fps_n, fps_d), 4),
                    "output_end_seconds": round(frame_to_seconds(out_e_f, fps_n, fps_d), 4),
                }
            )
        )
        cursor_frame = out_e_f

    total_out_s = round(frame_to_seconds(cursor_frame, fps_n, fps_d), 4)
    comp_ratio = round(total_out_s / max(0.1, edm.source_duration_seconds), 4)
    return edm.model_copy(
        update={
            "clips": rebuilt,
            "total_output_frames": cursor_frame,
            "total_output_seconds": total_out_s,
            "compression_ratio": comp_ratio,
        }
    )


def apply_corrective_pass(
    iteration: int,
    findings: list[AuditFinding],
    edm: EditDecisionManifest,
    subtitles: SubtitleManifest | None = None,
    sfx_manifest: CreativePlacementManifest | None = None,
    creative_manifest: CreativeEditManifest | None = None,
    transcript: TranscriptManifest | None = None,
    audio: AudioIntelligenceManifest | None = None,
    verified_report: VerifiedTranscriptReport | None = None,
) -> tuple[
    EditDecisionManifest,
    SubtitleManifest | None,
    CreativePlacementManifest | None,
    CreativeEditManifest | None,
    list[CorrectiveAction],
]:
    """Apply all safe, deterministic auto-fixable corrections for one bounded QA iteration."""
    actions: list[CorrectiveAction] = []
    act_idx = 1

    clips = sorted(edm.clips, key=lambda c: c.order_index)
    edm_changed = False
    sub_resync_needed = False

    drop_clip_ids: set[str] = set()
    drop_sfx_ids: set[str] = set()
    drop_vfx_ids: set[str] = set()

    for f in findings:
        if not f.auto_fixable:
            continue

        if f.suggested_action == "extend_clip_end" and f.suggested_delta_seconds > 0:
            for i, c in enumerate(clips):
                if c.clip_id == f.target_id:
                    add_frames = seconds_to_frame(f.suggested_delta_seconds, edm.fps_num, edm.fps_den)
                    next_limit = (
                        clips[i + 1].source_start_frame - 2
                        if i + 1 < len(clips) and clips[i + 1].source_start_frame > c.source_end_frame
                        else edm.total_source_frames
                    )
                    new_end = min(next_limit, c.source_end_frame + max(1, add_frames))
                    if new_end > c.source_end_frame:
                        clips[i] = c.model_copy(update={"source_end_frame": new_end})
                        edm_changed = True
                        sub_resync_needed = True
                        actions.append(
                            CorrectiveAction(
                                action_id=f"ACT{iteration}_{act_idx:03d}",
                                iteration=iteration,
                                finding_id=f.finding_id,
                                action_type="extend_clip_end",
                                target_id=c.clip_id,
                                delta_seconds=round(frame_to_seconds(new_end - c.source_end_frame, edm.fps_num, edm.fps_den), 3),
                                applied=True,
                                reason=f"Extended {c.clip_id} end to finish spoken sentence cleanly.",
                            )
                        )
                        act_idx += 1
                    break

        elif f.suggested_action == "extend_clip_start" and f.suggested_delta_seconds > 0:
            for i, c in enumerate(clips):
                if c.clip_id == f.target_id:
                    sub_frames = seconds_to_frame(f.suggested_delta_seconds, edm.fps_num, edm.fps_den)
                    prev_limit = (
                        clips[i - 1].source_end_frame + 2
                        if i > 0 and c.source_start_frame > clips[i - 1].source_end_frame
                        else 0
                    )
                    new_start = max(prev_limit, c.source_start_frame - max(1, sub_frames))
                    if new_start < c.source_start_frame:
                        clips[i] = c.model_copy(update={"source_start_frame": new_start})
                        edm_changed = True
                        sub_resync_needed = True
                        actions.append(
                            CorrectiveAction(
                                action_id=f"ACT{iteration}_{act_idx:03d}",
                                iteration=iteration,
                                finding_id=f.finding_id,
                                action_type="extend_clip_start",
                                target_id=c.clip_id,
                                delta_seconds=-round(frame_to_seconds(c.source_start_frame - new_start, edm.fps_num, edm.fps_den), 3),
                                applied=True,
                                reason=f"Extended {c.clip_id} start earlier to capture sentence opening.",
                            )
                        )
                        act_idx += 1
                    break

        elif f.suggested_action == "remove_abrupt_clip":
            if len(clips) - len(drop_clip_ids) > 1:
                drop_clip_ids.add(f.target_id)
                edm_changed = True
                sub_resync_needed = True
                actions.append(
                    CorrectiveAction(
                        action_id=f"ACT{iteration}_{act_idx:03d}",
                        iteration=iteration,
                        finding_id=f.finding_id,
                        action_type="remove_abrupt_clip",
                        target_id=f.target_id,
                        applied=True,
                        reason=f"Removed abrupt micro-clip {f.target_id} to smooth timeline pacing.",
                    )
                )
                act_idx += 1

        elif f.suggested_action == "drop_excess_sfx":
            drop_sfx_ids.add(f.target_id)
            actions.append(
                CorrectiveAction(
                    action_id=f"ACT{iteration}_{act_idx:03d}",
                    iteration=iteration,
                    finding_id=f.finding_id,
                    action_type="drop_excess_sfx",
                    target_id=f.target_id,
                    applied=True,
                    reason=f"Suppressed excess/cooldown-violating SFX {f.target_id}.",
                )
            )
            act_idx += 1

        elif f.suggested_action == "drop_excess_vfx":
            drop_vfx_ids.add(f.target_id)
            actions.append(
                CorrectiveAction(
                    action_id=f"ACT{iteration}_{act_idx:03d}",
                    iteration=iteration,
                    finding_id=f.finding_id,
                    action_type="drop_excess_vfx",
                    target_id=f.target_id,
                    applied=True,
                    reason=f"Suppressed excess visual effect {f.target_id} to respect preset limits.",
                )
            )
            act_idx += 1

        elif f.suggested_action == "clamp_audio_gain" and creative_manifest is not None and f.suggested_value is not None:
            am = creative_manifest.audio_mix
            if f.target_id == "GAME_BED":
                new_ms = [
                    m.model_copy(update={"recommended_gain_db": f.suggested_value})
                    if m.track_role == "game_audio"
                    else m
                    for m in am.track_measurements
                ]
                new_mix = am.model_copy(update={"game_gain_db": f.suggested_value, "track_measurements": new_ms})
            else:
                new_ms = [
                    m.model_copy(update={"recommended_gain_db": f.suggested_value})
                    if f"A{m.track_index}_{m.track_role}" == f.target_id
                    else m
                    for m in am.track_measurements
                ]
                new_v = f.suggested_value if "mic" in f.target_id or "discord" in f.target_id else am.voice_gain_db
                new_g = f.suggested_value if "game" in f.target_id else am.game_gain_db
                new_mix = am.model_copy(
                    update={"track_measurements": new_ms, "voice_gain_db": new_v, "game_gain_db": new_g}
                )
            creative_manifest = creative_manifest.model_copy(update={"audio_mix": new_mix})
            actions.append(
                CorrectiveAction(
                    action_id=f"ACT{iteration}_{act_idx:03d}",
                    iteration=iteration,
                    finding_id=f.finding_id,
                    action_type="clamp_audio_gain",
                    target_id=f.target_id,
                    new_value=f.suggested_value,
                    applied=True,
                    reason=f"Clamped {f.target_id} gain to {f.suggested_value:+.1f} dB to protect headroom/dialogue clarity.",
                )
            )
            act_idx += 1

        elif f.suggested_action == "resync_subtitles":
            sub_resync_needed = True

    if drop_clip_ids:
        clips = [c for c in clips if c.clip_id not in drop_clip_ids]
    if edm_changed:
        edm = _rebuild_edm_output_coordinates(edm, clips)

    if drop_sfx_ids and sfx_manifest is not None:
        new_decs = [
            d.model_copy(update={"action": "skip", "reason": "Suppressed by Phase 11 QA overuse audit."})
            if d.decision_id in drop_sfx_ids
            else d
            for d in sfx_manifest.decisions
        ]
        placed_sfx_cnt = sum(1 for d in new_decs if d.action == "place" and d.asset_category == "sound_effect")
        placed_meme_cnt = sum(1 for d in new_decs if d.action == "place" and d.asset_category != "sound_effect")
        total_placed = placed_sfx_cnt + placed_meme_cnt
        sfx_manifest = sfx_manifest.model_copy(
            update={
                "decisions": new_decs,
                "placed_sfx_count": placed_sfx_cnt,
                "placed_meme_count": placed_meme_cnt,
                "skipped_beat_count": len(new_decs) - total_placed,
                "effective_sfx_per_minute": round(total_placed / max(0.1, edm.total_output_seconds / 60.0), 2),
            }
        )

    if drop_vfx_ids and creative_manifest is not None:
        creative_manifest = creative_manifest.model_copy(
            update={"visual_effects": [fx for fx in creative_manifest.visual_effects if fx.effect_id not in drop_vfx_ids]}
        )

    if sub_resync_needed and subtitles is not None and transcript is not None:
        style = get_subtitle_style(subtitles.style_name)
        words, total_src, dropped = remap_transcript_to_edm(
            transcript=transcript,
            edm=edm,
            audio_manifest=audio,
            verified_report=verified_report,
        )
        cues = build_subtitle_cues(words, edm, style)
        sync_val = verify_subtitle_sync(cues, edm, style)
        subtitles = subtitles.model_copy(
            update={
                "edited_duration_seconds": edm.total_output_seconds,
                "total_source_words": total_src,
                "retained_words": len(words),
                "dropped_cut_words": dropped,
                "cues": cues,
                "sync_validation": sync_val,
            }
        )
        actions.append(
            CorrectiveAction(
                action_id=f"ACT{iteration}_{act_idx:03d}",
                iteration=iteration,
                finding_id="SUBTITLES",
                action_type="resync_subtitles",
                target_id="SUBTITLES",
                applied=True,
                reason=f"Re-synchronized {len(cues)} subtitle cues to updated cut boundaries (sync_valid={sync_val.is_valid}).",
            )
        )

    return edm, subtitles, sfx_manifest, creative_manifest, actions


def run_self_correction_loop(
    edm: EditDecisionManifest,
    profile: EditingProfile,
    transcript: TranscriptManifest | None = None,
    audio: AudioIntelligenceManifest | None = None,
    verified_report: VerifiedTranscriptReport | None = None,
    editorial_plan: EditorialPlanManifest | None = None,
    subtitles: SubtitleManifest | None = None,
    sfx_manifest: CreativePlacementManifest | None = None,
    creative_manifest: CreativeEditManifest | None = None,
    creative_preset: CreativePresetConfig | None = None,
    auto_fix: bool = True,
    max_iterations: int = 3,
) -> tuple[
    EditDecisionManifest,
    SubtitleManifest | None,
    CreativePlacementManifest | None,
    CreativeEditManifest | None,
    list[AuditFinding],
    list[AuditFinding],
    list[CorrectiveAction],
    list[HumanReviewItem],
    list[AuditIterationSummary],
]:
    """Run bounded audit -> auto-correct -> revalidate loop (guaranteed termination in <= max_iterations)."""
    max_iters = max(1, min(5, int(max_iterations)))
    initial_findings, human_reviews = audit_edit_package(
        edm=edm,
        profile=profile,
        transcript=transcript,
        editorial_plan=editorial_plan,
        subtitles=subtitles,
        sfx_manifest=sfx_manifest,
        creative_manifest=creative_manifest,
        creative_preset=creative_preset,
    )

    def _summarize(it: int, f_list: list[AuditFinding], applied_n: int) -> AuditIterationSummary:
        return AuditIterationSummary(
            iteration=it,
            quality_score=compute_quality_score(f_list),
            critical_count=sum(1 for f in f_list if f.severity == "critical"),
            high_count=sum(1 for f in f_list if f.severity == "high"),
            medium_count=sum(1 for f in f_list if f.severity == "medium"),
            low_count=sum(1 for f in f_list if f.severity == "low"),
            actions_applied=applied_n,
        )

    history: list[AuditIterationSummary] = [_summarize(0, initial_findings, 0)]
    all_actions: list[CorrectiveAction] = []
    cur_findings = initial_findings

    if auto_fix:
        for it in range(1, max_iters + 1):
            fixable = [f for f in cur_findings if f.auto_fixable]
            if not fixable:
                break
            edm, subtitles, sfx_manifest, creative_manifest, step_actions = apply_corrective_pass(
                iteration=it,
                findings=cur_findings,
                edm=edm,
                subtitles=subtitles,
                sfx_manifest=sfx_manifest,
                creative_manifest=creative_manifest,
                transcript=transcript,
                audio=audio,
                verified_report=verified_report,
            )
            if not step_actions:
                break
            all_actions.extend(step_actions)
            cur_findings, human_reviews = audit_edit_package(
                edm=edm,
                profile=profile,
                transcript=transcript,
                editorial_plan=editorial_plan,
                subtitles=subtitles,
                sfx_manifest=sfx_manifest,
                creative_manifest=creative_manifest,
                creative_preset=creative_preset,
            )
            history.append(_summarize(it, cur_findings, len(step_actions)))

    return (
        edm,
        subtitles,
        sfx_manifest,
        creative_manifest,
        initial_findings,
        cur_findings,
        all_actions,
        human_reviews,
        history,
    )
