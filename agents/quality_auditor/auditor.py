"""Independent Phase 11 Quality Auditor: inspects cuts, sentences, context, subtitles, audio, and creative FX."""

from __future__ import annotations

import re

from schemas.phase2 import TranscriptManifest
from schemas.phase5 import EditingProfile
from schemas.phase6 import EditorialPlanManifest
from schemas.phase7 import EditDecisionManifest
from schemas.phase8 import SubtitleManifest
from schemas.phase9 import CreativePlacementManifest
from schemas.phase10 import CreativeEditManifest, CreativePresetConfig
from schemas.phase11 import AuditFinding, HumanReviewItem

_SENTENCE_END_RE = re.compile(r"[.?!।…]+[\"'\)\]]*$")


def compute_quality_score(findings: list[AuditFinding]) -> float:
    """Compute a deterministic 0–100 editorial & technical quality score from findings."""
    penalties = {
        "critical": 25.0,
        "high": 10.0,
        "medium": 4.0,
        "low": 1.0,
    }
    total_pen = sum(penalties.get(f.severity, 2.0) for f in findings)
    return round(max(0.0, 100.0 - total_pen), 2)


def audit_edit_package(
    edm: EditDecisionManifest,
    profile: EditingProfile,
    transcript: TranscriptManifest | None = None,
    editorial_plan: EditorialPlanManifest | None = None,
    subtitles: SubtitleManifest | None = None,
    sfx_manifest: CreativePlacementManifest | None = None,
    creative_manifest: CreativeEditManifest | None = None,
    creative_preset: CreativePresetConfig | None = None,
) -> tuple[list[AuditFinding], list[HumanReviewItem]]:
    """Run an independent 7-category quality audit across the full Phase 7–10 edit package."""
    findings: list[AuditFinding] = []
    human_reviews: list[HumanReviewItem] = []
    f_idx = 1
    r_idx = 1

    def _add(
        severity: str,
        category: str,
        target_id: str,
        out_t: float,
        src_t: float,
        desc: str,
        auto_fixable: bool = False,
        action: str = "flag_human_review",
        delta: float = 0.0,
        val: float | None = None,
    ) -> None:
        nonlocal f_idx
        findings.append(
            AuditFinding(
                finding_id=f"QA{f_idx:04d}",
                severity=severity,  # type: ignore[arg-type]
                category=category,  # type: ignore[arg-type]
                target_id=target_id,
                output_time_seconds=round(max(0.0, out_t), 3),
                source_time_seconds=round(max(0.0, src_t), 3),
                description=desc,
                auto_fixable=auto_fixable,
                suggested_action=action,  # type: ignore[arg-type]
                suggested_delta_seconds=round(delta, 3),
                suggested_value=val,
            )
        )
        f_idx += 1

    def _add_review(
        category: str,
        target_id: str,
        out_t: float,
        confidence: float,
        question: str,
        rec: str,
    ) -> None:
        nonlocal r_idx
        human_reviews.append(
            HumanReviewItem(
                review_id=f"HR{r_idx:03d}",
                category=category,  # type: ignore[arg-type]
                target_id=target_id,
                output_time_seconds=round(max(0.0, out_t), 3),
                confidence=round(max(0.0, min(1.0, confidence)), 3),
                prompt_question=question,
                recommended_choice=rec,
            )
        )
        r_idx += 1

    clips = sorted(edm.clips, key=lambda c: c.order_index)

    # ------------------------------------------------------------------
    # 1. Timeline Structure & Invalid / Abrupt Cuts
    # ------------------------------------------------------------------
    if not clips:
        _add(
            "critical", "timeline_structure", "EDM", 0.0, 0.0,
            "EditDecisionManifest contains zero clips.", auto_fixable=False,
        )

    expected_out_frame = 0
    for c in clips:
        if c.source_end_frame <= c.source_start_frame or c.source_end_frame > edm.total_source_frames + 1:
            _add(
                "critical", "timeline_structure", c.clip_id, c.output_start_seconds, c.source_start_seconds,
                f"Clip {c.clip_id} has invalid source frame range [{c.source_start_frame}, {c.source_end_frame}) vs total {edm.total_source_frames}.",
                auto_fixable=False,
            )
        if abs(c.output_start_frame - expected_out_frame) > 2:
            _add(
                "high", "timeline_structure", c.clip_id, c.output_start_seconds, c.source_start_seconds,
                f"Non-contiguous output timeline gap/overlap at {c.clip_id} (expected frame {expected_out_frame}, got {c.output_start_frame}).",
                auto_fixable=False,
            )
        expected_out_frame = c.output_end_frame

        # Detect jarring abrupt micro-clips shorter than half the profile minimum shot duration
        abrupt_floor = max(1.2, min(2.0, profile.min_shot_duration_seconds * 0.5))
        if c.duration_seconds < abrupt_floor and len(clips) > 1:
            _add(
                "high", "cut_boundary", c.clip_id, c.output_start_seconds, c.source_start_seconds,
                f"Abrupt micro-clip {c.clip_id} ({c.duration_seconds:.2f}s < {abrupt_floor:.2f}s minimum).",
                auto_fixable=True,
                action="remove_abrupt_clip",
            )

    # Check redundant full_mix track accidentally left unmuted alongside separate mic/game tracks
    enabled_roles = {(t.role or "").lower() for t in edm.audio_tracks if t.enabled_on_timeline}
    if "full_mix" in enabled_roles and ("mic" in enabled_roles or "game_audio" in enabled_roles):
        _add(
            "high", "timeline_structure", "AUDIO_TRACKS", 0.0, 0.0,
            "Redundant 'full_mix' track is enabled alongside isolated mic/game tracks (causes double audio).",
            auto_fixable=False,
        )

    # ------------------------------------------------------------------
    # 2. Incomplete Sentences at Cut Boundaries (Mid-Word / Mid-Utterance Cuts)
    # ------------------------------------------------------------------
    if transcript is not None and transcript.merged_segments:
        segs = sorted(transcript.merged_segments, key=lambda s: (s.start, s.end))
        for idx, c in enumerate(clips):
            next_clip = clips[idx + 1] if idx + 1 < len(clips) else None
            prev_clip = clips[idx - 1] if idx > 0 else None
            end_flagged = False
            start_flagged = False

            for seg in segs:
                txt = seg.text.strip()
                if len(txt.split()) < 2:
                    continue

                # Case A: Clip ENDS in the middle of a spoken sentence!
                if not end_flagged and seg.start < c.source_end_seconds - 0.15 and seg.end > c.source_end_seconds + 0.35:
                    needed = seg.end - c.source_end_seconds
                    # Only auto-extend up to 3.0s and without colliding into next clip's source start
                    max_room = (
                        (next_clip.source_start_seconds - c.source_end_seconds - 0.1)
                        if (next_clip and next_clip.source_start_seconds > c.source_end_seconds)
                        else (edm.source_duration_seconds - c.source_end_seconds)
                    )
                    can_fix = 0.0 < needed <= 3.0 and max_room >= needed
                    _add(
                        "high" if needed >= 0.6 else "medium",
                        "incomplete_sentence",
                        c.clip_id,
                        c.output_end_seconds,
                        c.source_end_seconds,
                        f"Clip {c.clip_id} cuts off mid-sentence ({needed:.2f}s clipped off '{txt[:65]}').",
                        auto_fixable=can_fix,
                        action="extend_clip_end" if can_fix else "flag_human_review",
                        delta=min(3.0, needed + 0.15) if can_fix else 0.0,
                    )
                    end_flagged = True

                # Case B: Clip STARTS in the middle of a spoken sentence!
                if not start_flagged and seg.start < c.source_start_seconds - 0.35 and seg.end > c.source_start_seconds + 0.20:
                    needed_lead = c.source_start_seconds - seg.start
                    max_lead = (
                        (c.source_start_seconds - prev_clip.source_end_seconds - 0.1)
                        if (prev_clip and c.source_start_seconds > prev_clip.source_end_seconds)
                        else c.source_start_seconds
                    )
                    can_fix = 0.0 < needed_lead <= 2.5 and max_lead >= needed_lead
                    _add(
                        "medium",
                        "incomplete_sentence",
                        c.clip_id,
                        c.output_start_seconds,
                        c.source_start_seconds,
                        f"Clip {c.clip_id} starts mid-sentence ({needed_lead:.2f}s missing at start of '{txt[:65]}').",
                        auto_fixable=can_fix,
                        action="extend_clip_start" if can_fix else "flag_human_review",
                        delta=min(2.5, needed_lead + 0.15) if can_fix else 0.0,
                    )
                    start_flagged = True

                if end_flagged and start_flagged:
                    break

    # ------------------------------------------------------------------
    # 3. Missing Narrative Context & Low-Confidence Human Review Queue
    # ------------------------------------------------------------------
    for c in clips:
        if c.beat_role in ("climax", "payoff") and c.duration_seconds < 3.5:
            _add(
                "medium", "narrative_context", c.clip_id, c.output_start_seconds, c.source_start_seconds,
                f"Payoff/climax clip {c.clip_id} is very short ({c.duration_seconds:.1f}s) and may lack setup context.",
                auto_fixable=False,
            )
            _add_review(
                "narrative_context",
                c.clip_id,
                c.output_start_seconds,
                0.48,
                f"Clip {c.clip_id} ({c.beat_role}, {c.duration_seconds:.1f}s) may cut in too late before the payoff. Expand setup?",
                "Keep or extend lead-in by 2–3s in Resolve.",
            )

    if editorial_plan is not None:
        for dec in editorial_plan.decisions:
            if dec.decision == "review" or (dec.decision in ("keep", "shorten") and dec.confidence < 0.55):
                _add_review(
                    "narrative_context",
                    dec.decision_id,
                    dec.start_seconds,
                    dec.confidence,
                    f"Low-confidence editorial decision ({dec.decision}, conf={dec.confidence:.2f}): {dec.reason[:100]}",
                    f"Approve '{dec.decision}' or toggle keep/remove.",
                )

    # ------------------------------------------------------------------
    # 4. Subtitle Synchronization Audit
    # ------------------------------------------------------------------
    if subtitles is not None:
        sv = subtitles.sync_validation
        if sv.out_of_bounds_count > 0:
            _add(
                "critical", "subtitle_sync", "SUBTITLES", 0.0, 0.0,
                f"{sv.out_of_bounds_count} subtitle cue(s) fall outside edited timeline bounds.",
                auto_fixable=True, action="resync_subtitles",
            )
        if sv.overlap_count > 0:
            _add(
                "high", "subtitle_sync", "SUBTITLES", 0.0, 0.0,
                f"{sv.overlap_count} subtitle cue(s) overlap in playback time.",
                auto_fixable=True, action="resync_subtitles",
            )
        if sv.cut_boundary_crossing_count > 0:
            _add(
                "high", "subtitle_sync", "SUBTITLES", 0.0, 0.0,
                f"{sv.cut_boundary_crossing_count} subtitle cue(s) cross clip cut boundaries.",
                auto_fixable=True, action="resync_subtitles",
            )
        if sv.high_cps_warning_count > max(5, int(len(subtitles.cues) * 0.25)):
            _add(
                "low", "subtitle_sync", "SUBTITLES", 0.0, 0.0,
                f"{sv.high_cps_warning_count} cues exceed comfortable reading speed (max observed {sv.max_observed_cps:.1f} CPS).",
                auto_fixable=False,
            )

    # ------------------------------------------------------------------
    # 5. Audio Clipping & Mixing Balance Audit
    # ------------------------------------------------------------------
    if creative_manifest is not None:
        am = creative_manifest.audio_mix
        for m in am.track_measurements:
            projected_peak = m.measured_peak_dbfs + m.recommended_gain_db
            # Flag extreme overdrive (> +14 dB above 0 dBFS would distort even a soft limiter)
            if projected_peak > 12.0:
                safe_gain = round(max(0.0, 10.0 - m.measured_peak_dbfs), 2)
                _add(
                    "high", "audio_mixing", f"A{m.track_index}_{m.track_role}", 0.0, 0.0,
                    f"Track A{m.track_index} ({m.track_role}) projected peak +{projected_peak:.1f} dBFS risks audible limiter distortion.",
                    auto_fixable=True,
                    action="clamp_audio_gain",
                    val=safe_gain,
                )

        # Check voice vs game audio balance when both exist
        voice_ms = [m for m in am.track_measurements if m.track_role in ("mic", "discord_voice")]
        game_ms = [m for m in am.track_measurements if m.track_role == "game_audio"]
        if voice_ms and game_ms:
            eff_voice_lufs = voice_ms[0].measured_integrated_lufs + am.voice_gain_db
            eff_game_lufs = game_ms[0].measured_integrated_lufs + am.game_gain_db
            if eff_game_lufs > eff_voice_lufs - 3.0:
                new_game_gain = round(am.game_gain_db - (eff_game_lufs - (eff_voice_lufs - 6.0)), 2)
                _add(
                    "high", "audio_mixing", "GAME_BED", 0.0, 0.0,
                    f"Game audio ({eff_game_lufs:.1f} LUFS) sits too close to dialogue ({eff_voice_lufs:.1f} LUFS); may mask commentary.",
                    auto_fixable=True,
                    action="clamp_audio_gain",
                    val=max(-16.0, new_game_gain),
                )

    # ------------------------------------------------------------------
    # 6. Creative Effects Overuse Audit (SFX density, VFX density, Freeze cap)
    # ------------------------------------------------------------------
    dur_min = max(0.1, edm.total_output_seconds / 60.0)
    if sfx_manifest is not None:
        placed_sfx = [d for d in sfx_manifest.decisions if d.action == "place"]
        max_sfx_cap = (
            0
            if not profile.creative_taste.allow_sfx
            else max(1, int(round(dur_min * profile.creative_taste.max_sfx_per_minute + 0.99)))
        )
        if len(placed_sfx) > max_sfx_cap:
            # Flag lowest-scoring excess SFX for removal
            excess = sorted(placed_sfx, key=lambda d: d.match_score)[: len(placed_sfx) - max_sfx_cap]
            for d in excess:
                _add(
                    "medium", "creative_overuse", d.decision_id, d.output_start_seconds, 0.0,
                    f"SFX '{d.asset_title}' exceeds profile cap ({len(placed_sfx)} > {max_sfx_cap} allowed for {dur_min:.1f} min).",
                    auto_fixable=True,
                    action="drop_excess_sfx",
                )
        # Check SFX cooldown violations
        for a, b in zip(placed_sfx, placed_sfx[1:]):
            gap = b.output_start_seconds - a.output_start_seconds
            if gap < profile.creative_taste.sfx_cooldown_seconds - 0.5:
                _add(
                    "medium", "creative_overuse", b.decision_id, b.output_start_seconds, 0.0,
                    f"SFX '{b.asset_title}' fires only {gap:.1f}s after '{a.asset_title}' (< {profile.creative_taste.sfx_cooldown_seconds:.1f}s cooldown).",
                    auto_fixable=True,
                    action="drop_excess_sfx",
                )

    if creative_manifest is not None and creative_preset is not None:
        zooms = [fx for fx in creative_manifest.visual_effects if fx.effect_type in ("punch_zoom", "slow_zoom")]
        freezes = [fx for fx in creative_manifest.visual_effects if fx.effect_type == "freeze_frame"]
        max_z = (
            0
            if not creative_preset.allow_zooms
            else max(1, int(round(dur_min * creative_preset.max_zooms_per_minute + 0.99)))
        )
        if len(zooms) > max_z:
            for fx in sorted(zooms, key=lambda x: x.intensity)[: len(zooms) - max_z]:
                _add(
                    "medium", "creative_overuse", fx.effect_id, fx.output_start_seconds, 0.0,
                    f"Visual zoom {fx.effect_id} exceeds preset cap ({len(zooms)} > {max_z}).",
                    auto_fixable=True,
                    action="drop_excess_vfx",
                )
        if len(freezes) > creative_preset.max_freeze_frames_per_video:
            for fx in sorted(freezes, key=lambda x: x.intensity)[: len(freezes) - creative_preset.max_freeze_frames_per_video]:
                _add(
                    "medium", "creative_overuse", fx.effect_id, fx.output_start_seconds, 0.0,
                    f"Freeze frame {fx.effect_id} exceeds preset limit ({len(freezes)} > {creative_preset.max_freeze_frames_per_video}).",
                    auto_fixable=True,
                    action="drop_excess_vfx",
                )

    return findings, human_reviews
