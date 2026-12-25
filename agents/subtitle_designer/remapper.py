"""Post-cut word timestamp remapping, natural caption segmentation, keyword emphasis, and sync audit."""

from __future__ import annotations

import re
from typing import Any

from agents.subtitle_verifier.verifier import align_words_to_repaired_text, verify_segment_text
from schemas.phase2 import TranscriptManifest, TranscriptSegment
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase8 import (
    RemappedWord,
    SubtitleCue,
    SubtitleStylePreset,
    SubtitleSyncValidation,
    VerifiedTranscriptReport,
)

_HIGH_IMPACT_WORDS: set[str] = {
    "clutch",
    "dead",
    "died",
    "boss",
    "win",
    "won",
    "victory",
    "insane",
    "crazy",
    "wtf",
    "bro",
    "bhai",
    "wait",
    "what",
    "no",
    "yes",
    "lets",
    "go",
    "warning",
    "important",
    "error",
    "first",
    "finally",
    "destroyed",
    "no-hit",
    "nohit",
    "parry",
    "dodge",
}

_SENTENCE_END_RE = re.compile(r"[.?!।]+$")


def _normalize_word_token(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip()
    return cleaned


def _extract_segment_words(seg: TranscriptSegment) -> list[tuple[str, float, float, float]]:
    """Return `(word, start, end, prob)` tuples, interpolating evenly if word timestamps are absent."""
    if seg.words:
        out: list[tuple[str, float, float, float]] = []
        for w in seg.words:
            tok = _normalize_word_token(w.word)
            if not tok:
                continue
            s = max(seg.start, w.start)
            e = max(s + 0.02, min(seg.end + 0.05, w.end))
            out.append((tok, s, e, float(w.probability)))
        if out:
            return out

    tokens = [t for t in seg.text.strip().split() if t]
    if not tokens:
        return []
    span = max(0.1, seg.end - seg.start)
    step = span / len(tokens)
    return [
        (tok, seg.start + idx * step, seg.start + (idx + 1) * step, 0.85)
        for idx, tok in enumerate(tokens)
    ]


def _word_emphasis(
    token: str,
    src_start: float,
    src_end: float,
    audio_manifest: AudioIntelligenceManifest | None,
) -> tuple[bool, str]:
    """Identify high-impact words using acoustic excitement/laughter/screams + lexical cues."""
    bare = re.sub(r"[^\w'-]+", "", token, flags=re.UNICODE).lower()
    if audio_manifest is not None:
        for ev in audio_manifest.merged_events:
            if ev.event_type in ("scream", "excitement", "laughter", "group_reaction"):
                if ev.start_seconds <= src_end and ev.end_seconds >= src_start and ev.intensity >= 0.65:
                    if len(bare) >= 2:
                        return True, f"acoustic_{ev.event_type}"

    if "!" in token:
        return True, "exclamation"
    if len(bare) >= 3 and token.isupper() and token.isascii():
        return True, "uppercase_emphasis"
    if bare in _HIGH_IMPACT_WORDS:
        return True, "high_impact_keyword"
    return False, ""


def _find_matching_raw_segment(
    vseg: Any,
    transcript: TranscriptManifest,
) -> TranscriptSegment | None:
    """Match a VerifiedSegmentContext back to its exact raw Whisper segment by (track, winning_pass, time overlap).

    Never joins blindly by positional `segment_id`, because 3-pass reconciliation can insert or merge
    segments relative to Pass 1, which would otherwise cause an off-by-one speaker/timestamp shift!
    """
    vs_s = float(vseg.start)
    vs_e = max(vs_s + 0.05, float(vseg.end))
    target_track = int(vseg.track_index)
    win_pass = str(getattr(vseg, "winning_pass", "") or "")

    def _best_overlap(candidates: list[TranscriptSegment]) -> tuple[TranscriptSegment | None, float]:
        best_seg: TranscriptSegment | None = None
        best_iou = 0.0
        for seg in candidates:
            if seg.track_index != target_track:
                continue
            inter = max(0.0, min(vs_e, seg.end) - max(vs_s, seg.start))
            if inter <= 0.0:
                continue
            union = max(0.05, max(vs_e, seg.end) - min(vs_s, seg.start))
            iou = inter / union
            if iou > best_iou:
                best_iou = iou
                best_seg = seg
        return best_seg, best_iou

    # 1. Prefer the exact winning pass on the matching audio track
    for tr in transcript.tracks:
        if tr.audio_track_index != target_track:
            continue
        for ep in tr.extraction_passes:
            if ep.pass_name == win_pass:
                seg, iou = _best_overlap(ep.segments)
                if seg is not None and iou >= 0.45:
                    return seg
        # Fallback: any pass on the same track with strong overlap
        for ep in tr.extraction_passes:
            seg, iou = _best_overlap(ep.segments)
            if seg is not None and iou >= 0.55:
                return seg

    # 2. Final fallback: merged_segments on the exact same track with strong overlap
    seg, iou = _best_overlap(transcript.merged_segments)
    if seg is not None and iou >= 0.50:
        return seg
    return None


def _distribute_words_evenly(
    text: str,
    seg_start: float,
    seg_end: float,
) -> list[tuple[str, float, float, float]]:
    """Distribute verified words monotonically across [seg_start, seg_end] weighted by character length."""
    tokens = [t for t in text.strip().split() if t]
    if not tokens:
        return []
    span = max(0.12, seg_end - seg_start)
    weights = [max(1, len(re.sub(r"[^\w]+", "", t))) for t in tokens]
    total_w = float(sum(weights))
    cursor = seg_start
    out: list[tuple[str, float, float, float]] = []
    for tok, w in zip(tokens, weights):
        dur = span * (w / total_w)
        nxt = min(seg_end, cursor + max(0.03, dur))
        out.append((tok, round(cursor, 3), round(max(cursor + 0.02, nxt), 3), 0.90))
        cursor = nxt
    return out


def _words_from_verified_text(
    seg: TranscriptSegment,
    verified_text: str,
    was_modified: bool,
) -> list[tuple[str, float, float, float]]:
    """Align verified English text onto exact Whisper word timestamps via SequenceMatcher.

    Preserves millisecond-exact timestamps for all unchanged words, clamps anomalous Whisper
    leading-silence stretches, and guarantees strict monotonic word order.
    """
    _ = was_modified
    aligned = align_words_to_repaired_text(
        raw_words=seg.words,
        repaired_text=verified_text,
        seg_start=seg.start,
        seg_end=seg.end,
    )
    out: list[tuple[str, float, float, float]] = []
    prev_s = seg.start
    for w in aligned:
        ws = max(prev_s, float(w.start))
        we = max(ws + 0.02, float(w.end))
        out.append((w.word, round(ws, 3), round(we, 3), float(w.probability)))
        prev_s = ws
    return out


def remap_transcript_to_edm(
    transcript: TranscriptManifest,
    edm: EditDecisionManifest,
    audio_manifest: AudioIntelligenceManifest | None = None,
    verified_report: VerifiedTranscriptReport | None = None,
) -> tuple[list[RemappedWord], int, int]:
    """Remap Phase 2 word timestamps onto the edited Phase 7 output timeline.

    Words inside cut-out regions are dropped; words touching a cut boundary are strictly clamped
    inside their owning `EditDecisionClip` so captions never bleed across edits.
    When `verified_report` is provided, iterates directly over the reconciled verified segments
    and matches raw Whisper word timestamps by `(track_index, winning_pass, time_overlap)` so
    multi-pass reconciliation can never cause off-by-one speaker or timestamp drift.
    """
    remapped: list[RemappedWord] = []
    total_words = 0
    dropped = 0
    clips = sorted(edm.clips, key=lambda c: c.order_index)

    def _map_token(
        tok: str,
        w_start: float,
        w_end: float,
        prob: float,
        segment_id: str,
        track_index: int,
        speaker_label: str,
        is_non_speech: bool = False,
    ) -> None:
        nonlocal total_words, dropped
        if not tok:
            return
        total_words += 1
        mid = 0.5 * (w_start + w_end)
        matched_clip: EditDecisionClip | None = None
        for clip in clips:
            if clip.source_start_seconds <= mid <= clip.source_end_seconds:
                matched_clip = clip
                break
        if matched_clip is None:
            dropped += 1
            return

        clamped_src_s = max(matched_clip.source_start_seconds, w_start)
        clamped_src_e = min(matched_clip.source_end_seconds, max(clamped_src_s + 0.02, w_end))
        out_s = round(
            matched_clip.output_start_seconds + (clamped_src_s - matched_clip.source_start_seconds),
            3,
        )
        out_e = round(
            matched_clip.output_start_seconds + (clamped_src_e - matched_clip.source_start_seconds),
            3,
        )
        if out_e <= out_s:
            out_e = round(min(matched_clip.output_end_seconds, out_s + 0.04), 3)
        if out_e <= out_s:
            dropped += 1
            return

        if is_non_speech:
            emph, emph_reason = False, "non_speech_cue"
        else:
            emph, emph_reason = _word_emphasis(tok, clamped_src_s, clamped_src_e, audio_manifest)

        remapped.append(
            RemappedWord(
                word=tok,
                source_start=round(clamped_src_s, 3),
                source_end=round(clamped_src_e, 3),
                output_start=out_s,
                output_end=out_e,
                clip_id=matched_clip.clip_id,
                segment_id=segment_id,
                track_index=track_index,
                speaker_label=speaker_label or "HOST",
                probability=round(prob, 4),
                emphasized=emph,
                emphasis_reason=emph_reason,
            )
        )

    if verified_report is not None and verified_report.segments:
        for vseg in sorted(verified_report.segments, key=lambda s: (s.start, s.end, s.track_index)):
            if vseg.was_dropped or not vseg.verified_text.strip():
                continue
            raw_seg = _find_matching_raw_segment(vseg, transcript)
            if raw_seg is not None and raw_seg.words:
                word_tuples = _words_from_verified_text(raw_seg, vseg.verified_text, vseg.was_modified)
            else:
                word_tuples = _distribute_words_evenly(vseg.verified_text, vseg.start, vseg.end)
            for tok, w_start, w_end, prob in word_tuples:
                _map_token(
                    tok=tok,
                    w_start=w_start,
                    w_end=w_end,
                    prob=prob,
                    segment_id=vseg.segment_id or f"VSEG_{vseg.start:.2f}",
                    track_index=vseg.track_index,
                    speaker_label=vseg.speaker_label or "HOST",
                    is_non_speech=False,
                )
    else:
        for seg in sorted(transcript.merged_segments, key=lambda s: (s.start, s.end)):
            cleaned_txt, should_drop, _ = verify_segment_text(
                seg.text, glossary_terms=[], start=seg.start, end=seg.end
            )
            if should_drop or not cleaned_txt:
                continue
            word_tuples = _words_from_verified_text(
                seg, cleaned_txt, was_modified=(cleaned_txt.lower() != seg.text.strip().lower())
            )
            for tok, w_start, w_end, prob in word_tuples:
                _map_token(
                    tok=tok,
                    w_start=w_start,
                    w_end=w_end,
                    prob=prob,
                    segment_id=seg.segment_id or f"SEG_{seg.start:.2f}",
                    track_index=seg.track_index,
                    speaker_label=seg.speaker_label or "HOST",
                    is_non_speech=False,
                )

    # Inject verified YouTube-style expressions ([laughs], [inaudible], [sighs], [gasps], [screams])
    if verified_report is not None and verified_report.non_speech_cues:
        for idx, cue in enumerate(verified_report.non_speech_cues, start=1):
            _map_token(
                tok=cue.text,
                w_start=cue.source_start,
                w_end=cue.source_end,
                prob=cue.confidence,
                segment_id=f"EXPR_{idx:04d}",
                track_index=cue.track_index,
                speaker_label=cue.speaker_label or "HOST",
                is_non_speech=True,
            )

    # Group by (clip_id, track_index) in chronological order
    remapped.sort(key=lambda w: (w.clip_id, w.track_index, w.output_start, w.output_end))
    return remapped, total_words, dropped


def _clean_cue_text(words: list[RemappedWord], capitalize_start: bool) -> str:
    """Apply gentle, meaning-preserving spacing & capitalization cleanup."""
    raw = " ".join(w.word for w in words)
    raw = re.sub(r"\s+([,.;:!?])", r"\1", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if capitalize_start and raw and raw[0].isascii() and raw[0].isalpha():
        raw = raw[0].upper() + raw[1:]
    return raw


def _wrap_balanced_lines(text: str, max_chars_per_line: int, max_lines: int) -> list[str]:
    """Wrap caption text naturally into balanced lines without splitting words."""
    if len(text) <= max_chars_per_line or max_lines <= 1:
        return [text]

    tokens = text.split(" ")
    if max_lines == 2 and len(tokens) >= 2:
        # Pick the split index that best balances the two lines while respecting max_chars_per_line
        best_split: tuple[str, str] | None = None
        best_penalty = 10**9
        for i in range(1, len(tokens)):
            l1 = " ".join(tokens[:i])
            l2 = " ".join(tokens[i:])
            overflow = max(0, len(l1) - max_chars_per_line) + max(0, len(l2) - max_chars_per_line)
            imbalance = abs(len(l1) - len(l2))
            penalty = overflow * 100 + imbalance
            if penalty < best_penalty:
                best_penalty = penalty
                best_split = (l1, l2)
        if best_split is not None:
            return [best_split[0], best_split[1]]

    # Greedy multi-line wrap for max_lines >= 3
    lines: list[str] = []
    cur: list[str] = []
    for tok in tokens:
        candidate = " ".join([*cur, tok])
        if cur and len(candidate) > max_chars_per_line and len(lines) < max_lines - 1:
            lines.append(" ".join(cur))
            cur = [tok]
        else:
            cur.append(tok)
    if cur:
        lines.append(" ".join(cur))
    return lines[:max_lines]


def build_subtitle_cues(
    remapped_words: list[RemappedWord],
    edm: EditDecisionManifest,
    style: SubtitleStylePreset,
) -> list[SubtitleCue]:
    """Segment remapped words into readable, non-overlapping, cut-safe SubtitleCues."""
    if not remapped_words:
        return []

    clip_by_id = {c.clip_id: c for c in edm.clips}
    distinct_speakers = {w.speaker_label for w in remapped_words if w.speaker_label}
    include_speaker_tag = style.show_speaker_prefix and len(distinct_speakers) > 1

    groups: list[list[RemappedWord]] = []
    current: list[RemappedWord] = []
    max_total_chars = style.max_chars_per_line * style.max_lines

    def _flush() -> None:
        nonlocal current
        if current:
            groups.append(current)
            current = []

    for w in remapped_words:
        if not current:
            current.append(w)
            continue

        prev = current[-1]
        same_clip = w.clip_id == prev.clip_id
        same_track = w.track_index == prev.track_index
        same_speaker = w.speaker_label == prev.speaker_label
        # Strict sentence differentiation: NEVER merge two separate transcript segments into one cue!
        same_segment = (not w.segment_id or not prev.segment_id or w.segment_id == prev.segment_id)
        gap = w.output_start - prev.output_end
        projected_dur = w.output_end - current[0].output_start
        projected_chars = sum(len(x.word) + 1 for x in current) + len(w.word)
        prev_ended_sentence = bool(_SENTENCE_END_RE.search(prev.word))
        is_non_speech_boundary = (
            w.emphasis_reason == "non_speech_cue" or prev.emphasis_reason == "non_speech_cue"
        )
        # Split at natural dialogue pause or new exclamation clause (never glue two thoughts together!)
        pause_limit = min(0.35, style.pause_split_seconds)
        clause_break = (
            len(current) >= 4
            and (
                prev.word.endswith((",", ";", "—"))
                or (w.word and w.word[0].isupper() and w.word.rstrip(",.!?").lower() in {"oh", "wait", "bro", "hey", "please"})
            )
        )

        must_split = (
            not same_clip
            or not same_track
            or not same_speaker
            or not same_segment
            or is_non_speech_boundary
            or prev_ended_sentence
            or gap >= pause_limit
            or clause_break
            or len(current) >= style.max_words_per_cue
            or projected_dur > style.max_cue_duration_seconds
            or projected_chars > max_total_chars
        )
        if must_split:
            _flush()
        current.append(w)
    _flush()

    # Restore chronological playback order across tracks before finalizing per-track non-overlapping cues
    groups.sort(key=lambda g: (g[0].output_start, g[0].track_index))

    cues: list[SubtitleCue] = []
    last_idx_by_track: dict[int, int] = {}
    prev_ended_by_track: dict[int, bool] = {}

    for idx, grp in enumerate(groups, start=1):
        clip = clip_by_id[grp[0].clip_id]
        track_idx = grp[0].track_index
        speaker = grp[0].speaker_label or "HOST"

        start_s = max(clip.output_start_seconds, grp[0].output_start)
        raw_end_s = min(clip.output_end_seconds, max(start_s + 0.12, grp[-1].output_end))
        # Keep caption end tightly locked to spoken dialogue (at most +0.35s tail for readability)
        max_tail_end = min(
            clip.output_end_seconds,
            max(raw_end_s, min(start_s + style.min_cue_duration_seconds, raw_end_s + 0.35)),
        )
        desired_end = max_tail_end
        # Look ahead only to the next cue on the SAME audio track so simultaneous speakers don't clip each other
        for nxt_i in range(idx, len(groups)):
            if groups[nxt_i][0].track_index == track_idx and groups[nxt_i][0].clip_id == clip.clip_id:
                next_start = groups[nxt_i][0].output_start
                desired_end = min(desired_end, max(raw_end_s, next_start - 0.02))
                break
        end_s = round(max(start_s + 0.05, min(clip.output_end_seconds, desired_end)), 3)
        start_s = round(start_s, 3)

        # Guarantee strict monotonicity per audio track
        prev_pos = last_idx_by_track.get(track_idx)
        if prev_pos is not None and start_s < cues[prev_pos].end_seconds:
            if cues[prev_pos].clip_id == clip.clip_id:
                cues[prev_pos] = cues[prev_pos].model_copy(
                    update={"end_seconds": round(max(cues[prev_pos].start_seconds + 0.05, start_s - 0.01), 3)}
                )
            start_s = round(max(start_s, cues[prev_pos].end_seconds), 3)
            if end_s <= start_s:
                end_s = round(min(clip.output_end_seconds, start_s + 0.08), 3)

        cleaned = _clean_cue_text(grp, capitalize_start=prev_ended_by_track.get(track_idx, True))
        if include_speaker_tag:
            cleaned = f"[{speaker}] {cleaned}"
        lines = _wrap_balanced_lines(cleaned, style.max_chars_per_line, style.max_lines)

        highlighted = [
            w.word
            for w in grp
            if w.emphasized and w.word.strip()
        ]
        # Keep highlights selective (max 2 emphasized words per cue so captions stay readable)
        if len(highlighted) > 2:
            highlighted = highlighted[:2]

        dur = max(0.05, end_s - start_s)
        cps = round(len(cleaned) / dur, 2)
        last_idx_by_track[track_idx] = len(cues)
        cues.append(
            SubtitleCue(
                cue_index=idx,
                clip_id=clip.clip_id,
                track_index=track_idx,
                speaker_label=speaker,
                start_seconds=start_s,
                end_seconds=end_s,
                text=cleaned,
                lines=lines,
                highlighted_words=highlighted,
                words=grp,
                chars_per_second=cps,
            )
        )
        prev_ended_by_track[track_idx] = bool(_SENTENCE_END_RE.search(cleaned))

    return cues


def verify_subtitle_sync(
    cues: list[SubtitleCue],
    edm: EditDecisionManifest,
    style: SubtitleStylePreset,
) -> SubtitleSyncValidation:
    """Deterministically verify subtitle cues against the edited timeline boundaries."""
    clip_by_id = {c.clip_id: c for c in edm.clips}
    issues: list[str] = []
    oob = 0
    overlaps = 0
    crossings = 0
    high_cps = 0
    max_cps = 0.0
    tol = 0.05

    prev_end_by_track: dict[int, float] = {}
    for cue in cues:
        max_cps = max(max_cps, cue.chars_per_second)
        if cue.start_seconds < -tol or cue.end_seconds > edm.total_output_seconds + tol or cue.end_seconds <= cue.start_seconds:
            oob += 1
            issues.append(
                f"Cue #{cue.cue_index} ({cue.start_seconds:.2f}s–{cue.end_seconds:.2f}s) "
                f"out of edited timeline bounds [0, {edm.total_output_seconds:.2f}s]."
            )

        prev_end = prev_end_by_track.get(cue.track_index)
        if prev_end is not None and cue.start_seconds + 0.001 < prev_end:
            overlaps += 1
            issues.append(
                f"Cue #{cue.cue_index} (track {cue.track_index}) starts at {cue.start_seconds:.3f}s before previous cue ended ({prev_end:.3f}s)."
            )
        prev_end_by_track[cue.track_index] = cue.end_seconds

        clip = clip_by_id.get(cue.clip_id)
        if clip is not None:
            if cue.start_seconds < clip.output_start_seconds - tol or cue.end_seconds > clip.output_end_seconds + tol:
                crossings += 1
                issues.append(
                    f"Cue #{cue.cue_index} crosses cut boundary of {clip.clip_id} "
                    f"[{clip.output_start_seconds:.2f}s, {clip.output_end_seconds:.2f}s]."
                )

        if cue.chars_per_second > style.max_chars_per_second + 4.0:
            high_cps += 1

    is_valid = (oob == 0 and overlaps == 0 and crossings == 0)
    return SubtitleSyncValidation(
        is_valid=is_valid,
        total_cues=len(cues),
        out_of_bounds_count=oob,
        overlap_count=overlaps,
        cut_boundary_crossing_count=crossings,
        high_cps_warning_count=high_cps,
        max_observed_cps=round(max_cps, 2),
        issues=issues,
    )
