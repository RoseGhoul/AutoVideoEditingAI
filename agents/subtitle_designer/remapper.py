"""Post-cut word timestamp remapping, natural caption segmentation, keyword emphasis, and sync audit."""

from __future__ import annotations

import re

from schemas.phase2 import TranscriptManifest, TranscriptSegment
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase8 import (
    RemappedWord,
    SubtitleCue,
    SubtitleStylePreset,
    SubtitleSyncValidation,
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


def remap_transcript_to_edm(
    transcript: TranscriptManifest,
    edm: EditDecisionManifest,
    audio_manifest: AudioIntelligenceManifest | None = None,
) -> tuple[list[RemappedWord], int, int]:
    """Remap Phase 2 word timestamps onto the edited Phase 7 output timeline.

    Words inside cut-out regions are dropped; words touching a cut boundary are strictly clamped
    inside their owning `EditDecisionClip` so captions never bleed across edits.

    Returns `(remapped_words, total_source_words, dropped_cut_words)`.
    """
    remapped: list[RemappedWord] = []
    total_words = 0
    dropped = 0
    clips = sorted(edm.clips, key=lambda c: c.order_index)

    for seg in sorted(transcript.merged_segments, key=lambda s: (s.start, s.end)):
        raw_words = _extract_segment_words(seg)
        for tok, w_start, w_end, prob in raw_words:
            total_words += 1
            mid = 0.5 * (w_start + w_end)
            matched_clip: EditDecisionClip | None = None
            for clip in clips:
                if clip.source_start_seconds <= mid <= clip.source_end_seconds:
                    matched_clip = clip
                    break
            if matched_clip is None:
                dropped += 1
                continue

            # Map strictly inside matched_clip's output timeline bounds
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
                continue

            emph, emph_reason = _word_emphasis(tok, clamped_src_s, clamped_src_e, audio_manifest)
            remapped.append(
                RemappedWord(
                    word=tok,
                    source_start=round(clamped_src_s, 3),
                    source_end=round(clamped_src_e, 3),
                    output_start=out_s,
                    output_end=out_e,
                    clip_id=matched_clip.clip_id,
                    speaker_label=seg.speaker_label or "HOST",
                    probability=round(prob, 4),
                    emphasized=emph,
                    emphasis_reason=emph_reason,
                )
            )

    remapped.sort(key=lambda w: (w.output_start, w.output_end))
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
        same_speaker = w.speaker_label == prev.speaker_label
        gap = w.output_start - prev.output_end
        projected_dur = w.output_end - current[0].output_start
        projected_chars = sum(len(x.word) + 1 for x in current) + len(w.word)
        prev_ended_sentence = bool(_SENTENCE_END_RE.search(prev.word))

        must_split = (
            not same_clip
            or not same_speaker
            or gap >= style.pause_split_seconds
            or len(current) >= style.max_words_per_cue
            or projected_dur > style.max_cue_duration_seconds
            or projected_chars > max_total_chars
            or (prev_ended_sentence and len(current) >= 2)
        )
        if must_split:
            _flush()
        current.append(w)
    _flush()

    cues: list[SubtitleCue] = []
    prev_ended_sentence = True

    for idx, grp in enumerate(groups, start=1):
        clip = clip_by_id[grp[0].clip_id]
        speaker = grp[0].speaker_label or "HOST"

        start_s = max(clip.output_start_seconds, grp[0].output_start)
        raw_end_s = min(clip.output_end_seconds, max(start_s + 0.1, grp[-1].output_end))
        # Extend brief cues up to min_cue_duration_seconds without crossing clip end or next cue start
        desired_end = min(clip.output_end_seconds, max(raw_end_s, start_s + style.min_cue_duration_seconds))
        if idx < len(groups) and groups[idx][0].clip_id == clip.clip_id:
            next_start = groups[idx][0].output_start
            desired_end = min(desired_end, max(raw_end_s, next_start - 0.02))
        end_s = round(max(start_s + 0.05, min(clip.output_end_seconds, desired_end)), 3)
        start_s = round(start_s, 3)

        # Guarantee strict monotonicity vs previous cue
        if cues and start_s < cues[-1].end_seconds:
            if cues[-1].clip_id == clip.clip_id:
                cues[-1] = cues[-1].model_copy(update={"end_seconds": round(max(cues[-1].start_seconds + 0.05, start_s - 0.01), 3)})
            start_s = round(max(start_s, cues[-1].end_seconds), 3)
            if end_s <= start_s:
                end_s = round(min(clip.output_end_seconds, start_s + 0.08), 3)

        cleaned = _clean_cue_text(grp, capitalize_start=prev_ended_sentence)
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
        cues.append(
            SubtitleCue(
                cue_index=idx,
                clip_id=clip.clip_id,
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
        prev_ended_sentence = bool(_SENTENCE_END_RE.search(cleaned))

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

    prev_end: float | None = None
    for cue in cues:
        max_cps = max(max_cps, cue.chars_per_second)
        if cue.start_seconds < -tol or cue.end_seconds > edm.total_output_seconds + tol or cue.end_seconds <= cue.start_seconds:
            oob += 1
            issues.append(
                f"Cue #{cue.cue_index} ({cue.start_seconds:.2f}s–{cue.end_seconds:.2f}s) "
                f"out of edited timeline bounds [0, {edm.total_output_seconds:.2f}s]."
            )

        if prev_end is not None and cue.start_seconds + 0.001 < prev_end:
            overlaps += 1
            issues.append(
                f"Cue #{cue.cue_index} starts at {cue.start_seconds:.3f}s before previous cue ended ({prev_end:.3f}s)."
            )
        prev_end = cue.end_seconds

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
