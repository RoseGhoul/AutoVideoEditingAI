"""Context-aware Comedy & Creative Director with Taste-Profile restraint and repetition penalties."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from core.asset_library import AssetLibrary
from core.timeline_mapper import seconds_to_frame
from schemas.phase2 import TranscriptManifest
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase4 import VisualIntelligenceManifest
from schemas.phase5 import EditingProfile
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase8 import VerifiedTranscriptReport
from schemas.phase9 import (
    ComedicBeatCandidate,
    CreativePlacementDecision,
    CreativePlacementManifest,
    EmotionalTone,
)
from schemas.phase12 import PersonalEditingProfile
from learning.profile_manager import filter_and_score_sfx_with_preferences

_TRANSCRIPT_TRIGGERS: list[tuple[re.Pattern[str], EmotionalTone, str, float]] = [
    (
        re.compile(r"\b(dead|died|death|rip|failed|fail|lag|lagging|stuck|wrong|error)\b", re.I),
        "fail_death",
        "death fail mission failed bruh error",
        0.82,
    ),
    (
        re.compile(r"\b(clutch|victory|won|win|finally|lets go|let's go|easy|headshot|parry|no-?hit|ko|nice)\b", re.I),
        "victory_hype",
        "victory clutch lets go headshot perfect nice",
        0.82,
    ),
    (
        re.compile(r"\b(what|wait|huh|whoa|woah|wtf|nani|surprise|surprised|shocked|hp)\b", re.I),
        "shock",
        "surprised shocked vine boom huh wait a minute",
        0.74,
    ),
    (
        re.compile(r"\b(bonk|slap|punch|smack|hit|boom|yeet|destroyed)\b", re.I),
        "combat_impact",
        "bonk punch slap boom combat impact",
        0.78,
    ),
    (
        re.compile(r"\b(bro|bhai|lol|lmao|haha|crazy|stupid|bruh|sike|joking)\b", re.I),
        "funny_absurd",
        "funny laugh bruh lol sike cartoon",
        0.72,
    ),
]


def _find_owning_clip(source_time: float, clips: list[EditDecisionClip]) -> EditDecisionClip | None:
    for clip in clips:
        if clip.source_start_seconds <= source_time <= clip.source_end_seconds:
            return clip
    return None


def _collect_blocked_spans(
    audio: AudioIntelligenceManifest | None,
    visual: VisualIntelligenceManifest | None,
    forbidden_contexts: list[str],
) -> list[tuple[float, float, str]]:
    """Collect source-time spans where memes/SFX must NEVER be placed."""
    forbidden = {c.strip().lower() for c in forbidden_contexts}
    spans: list[tuple[float, float, str]] = []
    if visual is not None:
        for ev in visual.events:
            et = ev.event_type.lower()
            if "cutscene" in et and "cutscene" in forbidden:
                spans.append((ev.start_seconds, ev.end_seconds, "cutscene"))
            elif "tutorial" in et and "tutorial_step" in forbidden:
                spans.append((ev.start_seconds, ev.end_seconds, "tutorial_step"))
            elif et in forbidden:
                spans.append((ev.start_seconds, ev.end_seconds, et))
    if audio is not None:
        for ev in audio.merged_events:
            et = ev.event_type.lower()
            if et in forbidden:
                spans.append((ev.start_seconds, ev.end_seconds, et))
    return spans


def _blocked_reason(source_time: float, blocked_spans: list[tuple[float, float, str]]) -> str | None:
    for s, e, label in blocked_spans:
        if s <= source_time <= e:
            return label
    return None


def extract_comedic_beats(
    edm: EditDecisionManifest,
    profile: EditingProfile,
    transcript: TranscriptManifest | None = None,
    audio: AudioIntelligenceManifest | None = None,
    visual: VisualIntelligenceManifest | None = None,
    verified_report: VerifiedTranscriptReport | None = None,
) -> list[ComedicBeatCandidate]:
    """Identify candidate moments on the edited output timeline suitable for SFX or meme accents.

    When `verified_report` (from SubtitleVerifierAgent) is provided, editorial context drives SFX
    placement strictly on verified `sfx_eligible` moments and genuine `[laughs]` cues rather than
    raw unverified speech or noisy acoustic triggers.
    """
    clips = sorted(edm.clips, key=lambda c: c.order_index)
    if not clips:
        return []

    blocked_spans = _collect_blocked_spans(audio, visual, profile.creative_taste.never_place_during)
    raw_beats: list[ComedicBeatCandidate] = []

    def _add_beat(
        src_time: float,
        trigger: str,
        tone: EmotionalTone,
        intensity: float,
        query: str,
        summary: str,
    ) -> None:
        clip = _find_owning_clip(src_time, clips)
        if clip is None:
            return
        out_t = round(clip.output_start_seconds + (src_time - clip.source_start_seconds), 3)
        # Keep a small buffer from the very end of the edited timeline so SFX isn't truncated
        if out_t > max(0.0, edm.total_output_seconds - 0.5):
            return
        frame_off = seconds_to_frame(out_t, edm.fps_num, edm.fps_den)
        raw_beats.append(
            ComedicBeatCandidate(
                beat_id="",
                clip_id=clip.clip_id,
                output_time_seconds=out_t,
                output_frame_offset=frame_off,
                source_time_seconds=round(src_time, 3),
                trigger_type=trigger,
                desired_tone=tone,
                intensity=round(min(1.0, max(0.1, intensity)), 3),
                context_query=query,
                context_summary=summary,
                blocked_context=_blocked_reason(src_time, blocked_spans),
            )
        )

    valid_tones: set[str] = {
        "shock",
        "fail_death",
        "victory_hype",
        "funny_absurd",
        "combat_impact",
        "confusion",
        "awkward_pause",
        "tension_warning",
        "neutral",
    }

    if verified_report is not None:
        # 1A. Primary Context-Driven Beats from SubtitleVerifierAgent (placed AT punchline/payoff time!)
        for vseg in verified_report.segments:
            if vseg.was_dropped or not vseg.sfx_eligible or vseg.intent == "normal_callout":
                continue
            tone: EmotionalTone = (
                vseg.sfx_tone if vseg.sfx_tone in valid_tones else "funny_absurd"  # type: ignore[assignment]
            )
            # Land the SFX on the exact trigger word / end-of-punchline rather than sentence start!
            trigger_t = (
                vseg.sfx_trigger_time
                if vseg.sfx_trigger_time is not None
                else max(vseg.start, vseg.end - 0.15)
            )
            _add_beat(
                trigger_t,
                f"verified_{vseg.intent}",
                tone,
                max(0.65, vseg.sfx_intensity),
                vseg.sfx_query or vseg.verified_text[:80],
                f"Verified {vseg.intent} [{vseg.speaker_label}]: {vseg.verified_text[:80]}",
            )

        # 1B. Verified genuine [laughs] / [screams] non-speech cues
        for cue in verified_report.non_speech_cues:
            if cue.cue_type == "laughs":
                _add_beat(
                    round(cue.source_start + 0.1, 3),
                    "verified_laugh",
                    "funny_absurd",
                    max(0.72, cue.intensity),
                    "funny laugh lol hehe bruh sike",
                    f"Verified [laughs] ({cue.speaker_label}, conf={cue.confidence:.2f})",
                )
            elif cue.cue_type == "screams":
                _add_beat(
                    round(cue.source_start + 0.05, 3),
                    "verified_scream",
                    "shock",
                    max(0.85, cue.intensity),
                    "shocked surprised scream vine boom oh no",
                    f"Verified [screams] ({cue.speaker_label}, conf={cue.confidence:.2f})",
                )

        # 1C. Only unmistakable extreme screams when not already captured
        if audio is not None:
            for ev in audio.merged_events:
                if ev.event_type == "scream" and ev.intensity >= 0.90 and ev.confidence >= 0.80:
                    _add_beat(
                        ev.peak_seconds,
                        "acoustic_scream",
                        "shock",
                        ev.intensity,
                        "shocked surprised scream vine boom oh no",
                        f"Extreme acoustic scream ({ev.speaker_label}, int={ev.intensity:.2f})",
                    )
    else:
        # Fallback mode (when called directly without verified_report)
        if audio is not None:
            for ev in audio.merged_events:
                if ev.event_type == "scream" and ev.intensity >= 0.65:
                    _add_beat(
                        ev.peak_seconds,
                        "acoustic_scream",
                        "shock",
                        ev.intensity,
                        "shocked surprised scream vine boom oh no",
                        f"Acoustic scream ({ev.speaker_label}, int={ev.intensity:.2f})",
                    )
                elif ev.event_type in ("laughter", "group_reaction") and ev.intensity >= 0.65:
                    _add_beat(
                        ev.peak_seconds,
                        f"acoustic_{ev.event_type}",
                        "funny_absurd",
                        ev.intensity,
                        "laugh lol hehe funny bruh",
                        f"Acoustic {ev.event_type} ({ev.speaker_label}, int={ev.intensity:.2f})",
                    )
                elif ev.event_type == "excitement" and ev.intensity >= 0.72:
                    _add_beat(
                        ev.peak_seconds,
                        "acoustic_excitement",
                        "victory_hype",
                        ev.intensity,
                        "lets go hype clutch victory yooo inhuman reaction",
                        f"Acoustic excitement ({ev.speaker_label}, int={ev.intensity:.2f})",
                    )
                elif ev.event_type == "game_impact" and ev.intensity >= 0.75:
                    _add_beat(
                        ev.peak_seconds,
                        "game_impact",
                        "combat_impact",
                        ev.intensity,
                        "bonk punch slap boom combat impact sword hit",
                        f"Game audio impact (int={ev.intensity:.2f})",
                    )

        if transcript is not None:
            for seg in transcript.merged_segments:
                txt = seg.text.strip()
                if not txt:
                    continue
                for pat, tone, base_q, inten in _TRANSCRIPT_TRIGGERS:
                    if pat.search(txt):
                        _add_beat(
                            seg.start,
                            "transcript_quote",
                            tone,
                            inten,
                            f"{base_q} {txt[:80]}",
                            f"Dialogue [{seg.speaker_label}]: {txt[:80]}",
                        )
                        break

    # 3. Phase 4 Visual & HUD/OCR Triggers (unmistakable death/victory banners)
    if visual is not None:
        for ev in visual.events:
            low_reason = ev.reason.lower()
            if any(k in low_reason for k in ("you died", "defeat", "game over", "eliminated")):
                _add_beat(
                    ev.start_seconds,
                    "visual_death_hud",
                    "fail_death",
                    max(0.84, ev.intensity),
                    "death dead mission failed super mario death bruh",
                    f"Visual HUD event: {ev.reason[:90]}",
                )
            elif any(k in low_reason for k in ("victory", "boss felled", "great enemy felled", "nightlord felled", "slain")):
                _add_beat(
                    ev.start_seconds,
                    "visual_victory_hud",
                    "victory_hype",
                    max(0.82, ev.intensity),
                    "victory perfect ko headshot ladies and gentleman we got him",
                    f"Visual HUD event: {ev.reason[:90]}",
                )
            elif verified_report is None and ev.event_type == "visual_action_burst" and ev.intensity >= 0.78:
                _add_beat(
                    ev.start_seconds + 0.5,
                    "visual_combat_peak",
                    "combat_impact",
                    ev.intensity,
                    "punch bonk sword combat hit boom impact",
                    f"Visual combat burst (int={ev.intensity:.2f})",
                )

    # Deduplicate beats within 4.0s on the edited output timeline, keeping highest-intensity signal
    raw_beats.sort(key=lambda b: (b.output_time_seconds, -b.intensity))
    deduped: list[ComedicBeatCandidate] = []
    for beat in raw_beats:
        if deduped and abs(beat.output_time_seconds - deduped[-1].output_time_seconds) < 4.0:
            if beat.intensity > deduped[-1].intensity and beat.blocked_context is None:
                deduped[-1] = beat
            continue
        deduped.append(beat)

    return [
        b.model_copy(update={"beat_id": f"B{idx:04d}"})
        for idx, b in enumerate(deduped, start=1)
    ]


def _asset_family_key(title: str) -> str:
    """Group closely related SFX variants (e.g. 'wait a minute' / 'wait a minute who are you') to prevent repetition."""
    toks = re.findall(r"[a-z0-9]+", title.lower())
    if not toks:
        return title.lower().strip()
    return "_".join(toks[:2])


def plan_creative_placements(
    beats: list[ComedicBeatCandidate],
    library: AssetLibrary,
    edm: EditDecisionManifest,
    profile: EditingProfile,
    youtube_safe_only: bool | None = None,
    elapsed_seconds: float = 0.0,
    personal_profile: PersonalEditingProfile | None = None,
) -> CreativePlacementManifest:
    """Select contextually relevant memes/SFX while enforcing cooldowns, family diversity, and restraint."""
    taste = profile.creative_taste
    eff_yt_safe = taste.youtube_safe_only if youtube_safe_only is None else youtube_safe_only
    warnings: list[str] = []

    all_assets = library.list_assets()
    total_assets = len(all_assets)
    if total_assets == 0:
        warnings.append("Asset library is empty; no SFX or memes available for placement.")

    dur_minutes = max(0.1, edm.total_output_seconds / 60.0)
    max_sfx_allowed = (
        0
        if not taste.allow_sfx or taste.max_sfx_per_minute <= 0
        else max(1, int(math.ceil(dur_minutes * taste.max_sfx_per_minute)))
    )

    decisions: list[CreativePlacementDecision] = []
    placed_sfx = 0
    placed_memes = 0
    last_placed_time: float | None = None
    last_asset_used_at: dict[str, float] = {}
    last_family_used_at: dict[str, float] = {}

    for idx, beat in enumerate(beats, start=1):
        dec_id = f"FX{idx:04d}"

        if not taste.allow_sfx and not taste.allow_memes:
            decisions.append(
                CreativePlacementDecision(
                    decision_id=dec_id,
                    beat_id=beat.beat_id,
                    clip_id=beat.clip_id,
                    action="skip",
                    output_start_seconds=beat.output_time_seconds,
                    output_end_seconds=beat.output_time_seconds,
                    output_frame_offset=beat.output_frame_offset,
                    reason=f"Profile '{profile.name}' disables memes & SFX to preserve clarity/immersion.",
                )
            )
            continue

        if beat.blocked_context is not None:
            decisions.append(
                CreativePlacementDecision(
                    decision_id=dec_id,
                    beat_id=beat.beat_id,
                    clip_id=beat.clip_id,
                    action="skip",
                    output_start_seconds=beat.output_time_seconds,
                    output_end_seconds=beat.output_time_seconds,
                    output_frame_offset=beat.output_frame_offset,
                    reason=f"Skipped to protect forbidden context '{beat.blocked_context}'.",
                )
            )
            continue

        if placed_sfx >= max_sfx_allowed:
            decisions.append(
                CreativePlacementDecision(
                    decision_id=dec_id,
                    beat_id=beat.beat_id,
                    clip_id=beat.clip_id,
                    action="skip",
                    output_start_seconds=beat.output_time_seconds,
                    output_end_seconds=beat.output_time_seconds,
                    output_frame_offset=beat.output_frame_offset,
                    reason=(
                        f"Chose no effect: SFX budget ({max_sfx_allowed} for {edm.total_output_seconds:.1f}s) "
                        f"already reached ({taste.max_sfx_per_minute:.1f}/min cap)."
                    ),
                )
            )
            continue

        if last_placed_time is not None and (beat.output_time_seconds - last_placed_time) < taste.sfx_cooldown_seconds:
            decisions.append(
                CreativePlacementDecision(
                    decision_id=dec_id,
                    beat_id=beat.beat_id,
                    clip_id=beat.clip_id,
                    action="skip",
                    output_start_seconds=beat.output_time_seconds,
                    output_end_seconds=beat.output_time_seconds,
                    output_frame_offset=beat.output_frame_offset,
                    reason=(
                        f"Chose no effect: cooldown active ({beat.output_time_seconds - last_placed_time:.1f}s "
                        f"< {taste.sfx_cooldown_seconds:.1f}s)."
                    ),
                )
            )
            continue

        # Exclude recently used assets AND recently used SFX family variants for variety!
        recently_used = {
            aid
            for aid, used_t in last_asset_used_at.items()
            if (beat.output_time_seconds - used_t) < taste.same_asset_cooldown_seconds
        }
        recently_used_families = {
            fam
            for fam, used_t in last_family_used_at.items()
            if (beat.output_time_seconds - used_t) < max(120.0, taste.same_asset_cooldown_seconds)
        }
        remaining_timeline = max(0.5, edm.total_output_seconds - beat.output_time_seconds)
        max_dur = min(taste.max_sfx_duration_seconds, remaining_timeline)

        raw_hits = library.search(
            query=beat.context_query,
            category="sound_effect",
            desired_tone=beat.desired_tone,
            max_duration_seconds=max_dur,
            youtube_safe_only=eff_yt_safe,
            exclude_ids=recently_used,
            top_k=10,
        )
        diverse_hits = [
            h for h in raw_hits if _asset_family_key(h.asset.title) not in recently_used_families
        ]
        hits = diverse_hits or raw_hits

        if personal_profile is not None and hits:
            personalized_hits = []
            for h in hits:
                allowed, adj_score, pref_note = filter_and_score_sfx_with_preferences(
                    asset_id=h.asset.asset_id,
                    emotional_tone=h.asset.emotional_tone,
                    base_score=h.total_score,
                    personal=personal_profile,
                )
                if not allowed:
                    continue
                new_reason = f"{h.match_reason}; {pref_note}" if pref_note else h.match_reason
                personalized_hits.append(
                    h.model_copy(update={"total_score": adj_score, "match_reason": new_reason})
                )
            personalized_hits.sort(key=lambda x: -x.total_score)
            hits = personalized_hits

        if not hits or hits[0].total_score < taste.min_match_score:
            best_score = hits[0].total_score if hits else 0.0
            decisions.append(
                CreativePlacementDecision(
                    decision_id=dec_id,
                    beat_id=beat.beat_id,
                    clip_id=beat.clip_id,
                    action="skip",
                    output_start_seconds=beat.output_time_seconds,
                    output_end_seconds=beat.output_time_seconds,
                    output_frame_offset=beat.output_frame_offset,
                    match_score=best_score,
                    reason=(
                        f"Chose no effect: best asset match ({best_score:.2f}) below profile threshold "
                        f"({taste.min_match_score:.2f}) for '{beat.context_summary}'."
                    ),
                )
            )
            continue

        best = hits[0]
        asset = best.asset
        end_s = round(min(edm.total_output_seconds, beat.output_time_seconds + asset.duration_seconds), 3)
        decisions.append(
            CreativePlacementDecision(
                decision_id=dec_id,
                beat_id=beat.beat_id,
                clip_id=beat.clip_id,
                action="place",
                asset_id=asset.asset_id,
                asset_title=asset.title,
                asset_category=asset.category,
                asset_file_path=asset.file_path,
                output_start_seconds=beat.output_time_seconds,
                output_end_seconds=end_s,
                output_frame_offset=beat.output_frame_offset,
                target_track_type="audio" if asset.category == "sound_effect" else "video",
                target_track_name="A_AI_SFX" if asset.category == "sound_effect" else "V2_AI_Memes",
                match_score=best.total_score,
                reason=f"Matched '{asset.title}' ({best.match_reason}) to {beat.context_summary}.",
            )
        )
        placed_sfx += 1 if asset.category == "sound_effect" else 0
        placed_memes += 1 if asset.category != "sound_effect" else 0
        last_placed_time = beat.output_time_seconds
        last_asset_used_at[asset.asset_id] = beat.output_time_seconds
        last_family_used_at[_asset_family_key(asset.title)] = beat.output_time_seconds

    skipped_count = sum(1 for d in decisions if d.action == "skip")
    eff_per_min = round(placed_sfx / dur_minutes, 2) if dur_minutes > 0 else 0.0

    return CreativePlacementManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        media_id=edm.media_id,
        source_path=edm.source_path,
        profile_name=profile.name,
        edited_duration_seconds=edm.total_output_seconds,
        library_total_assets=total_assets,
        youtube_safe_only=eff_yt_safe,
        candidate_beats_evaluated=len(beats),
        placed_sfx_count=placed_sfx,
        placed_meme_count=placed_memes,
        skipped_beat_count=skipped_count,
        effective_sfx_per_minute=eff_per_min,
        decisions=decisions,
        elapsed_seconds=round(elapsed_seconds, 3),
        cache_dir=edm.cache_dir,
        cache_hit=False,
        warnings=warnings,
    )
