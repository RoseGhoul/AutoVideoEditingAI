"""Subtitle Verifier Agent: 3-pass consensus reconciliation, Gaming Context Engine, YouTube-style expressions, and SFX intent."""

from __future__ import annotations

import difflib
import logging
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from agents.subtitle_verifier.gaming_context import (
    GameContextProfile,
    apply_gaming_term_repairs,
    build_gaming_context,
    count_gaming_glossary_hits,
)
from integrations.llm.base import LlmError, LlmProvider
from schemas.phase2 import (
    TranscriptManifest,
    TranscriptPassResult,
    TranscriptSegment,
    TranscriptWord,
    VadSummary,
)
from schemas.phase3 import AcousticEvent, AudioIntelligenceManifest, AudioTimelinePoint
from schemas.phase4 import VisualIntelligenceManifest
from schemas.phase8 import (
    NonSpeechCue,
    SegmentIntent,
    VerifiedSegmentContext,
    VerifiedTranscriptReport,
)

logger = logging.getLogger("ave.subtitle_verifier")

# Known Whisper silence/end-of-chunk hallucination phrases when short or standalone
_WHISPER_HALLUCINATION_EXACT: set[str] = {
    "thank you",
    "thank you.",
    "thank you!",
    "thank you very much",
    "thank you very much.",
    "thanks for watching",
    "thanks for watching.",
    "thanks for watching!",
    "please subscribe",
    "subscribe",
    "like and subscribe",
    "subtitles by the amara.org community",
    "amara.org",
    "mbc",
    "you",
    "you.",
    "...",
    ".",
    ",",
    "bye.",
    "bye-bye.",
    "music",
    "[music]",
    "(music)",
}

# Multi-word residual Hindi/Hinglish phrases -> natural English (ordered longest-first)
_HINGLISH_PHRASE_TO_ENGLISH: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bkya\s+kar\s+rah[aei]\s*(?:hai|ho|hain)?\b", re.I), "what are you doing"),
    (re.compile(r"\bkya\s+hua\b", re.I), "what happened"),
    (re.compile(r"\bkya\s+hai\b", re.I), "what is it"),
    (re.compile(r"\bmar\s+gay[aei]\b", re.I), "I'm dead"),
    (re.compile(r"\bmarr\s+gay[aei]\b", re.I), "I'm dead"),
    (re.compile(r"\bbacha\s*lo\b", re.I), "save me"),
    (re.compile(r"\bbachao\b", re.I), "help me"),
    (re.compile(r"\bchal[ao]?\s+bhai\b", re.I), "let's go bro"),
    (re.compile(r"\barey?\s+bhai\b", re.I), "hey bro"),
    (re.compile(r"\barre\s+bhai\b", re.I), "hey bro"),
    (re.compile(r"\barey?\s+yaar\b", re.I), "oh man"),
    (re.compile(r"\barre\s+yaar\b", re.I), "oh man"),
    (re.compile(r"\babey?\s+yaar\b", re.I), "come on man"),
    (re.compile(r"\bbhai\s+sahab\b", re.I), "oh man"),
    (re.compile(r"\bruk\s+jao?\b", re.I), "wait"),
    (re.compile(r"\bchhod\s+d[eo]\b", re.I), "leave it"),
    (re.compile(r"\btheek\s+hai\b", re.I), "alright"),
    (re.compile(r"\bthik\s+hai\b", re.I), "alright"),
    (re.compile(r"\bpata\s+nahi\b", re.I), "I don't know"),
    (re.compile(r"\bkuch\s+nahi\b", re.I), "nothing"),
    (re.compile(r"\bbahut\s+badhiya\b", re.I), "awesome"),
    (re.compile(r"\bbohot\s+badhiya\b", re.I), "awesome"),
    (re.compile(r"\bmujhe\s+bhi\b", re.I), "me too"),
    (re.compile(r"\bidhar\s+aa[o]?\b", re.I), "come here"),
]

# Single-word residual Hindi/Hinglish slang -> natural English (strict word boundaries)
_HINGLISH_WORD_TO_ENGLISH: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bbhai(?:ya)?\b", re.I), "bro"),
    (re.compile(r"\byaar\b", re.I), "man"),
    (re.compile(r"\barey\b", re.I), "hey"),
    (re.compile(r"\barre\b", re.I), "hey"),
    (re.compile(r"\babey\b", re.I), "hey"),
    (re.compile(r"\bchalo\b", re.I), "let's go"),
    (re.compile(r"\bruko\b", re.I), "wait"),
    (re.compile(r"\bnahin?\b", re.I), "no"),
    (re.compile(r"\bhaan\b", re.I), "yeah"),
    (re.compile(r"\bachh?a\b", re.I), "okay"),
    (re.compile(r"\bjaldi\b", re.I), "hurry"),
    (re.compile(r"\bbhaago?\b", re.I), "run"),
    (re.compile(r"\bmaaro\b", re.I), "hit it"),
    (re.compile(r"\bdekho\b", re.I), "look"),
    (re.compile(r"\bsuno\b", re.I), "listen"),
    (re.compile(r"\bidhar\b", re.I), "over here"),
    (re.compile(r"\budhar\b", re.I), "over there"),
    (re.compile(r"\bkyun\b", re.I), "why"),
    (re.compile(r"\bkaise\b", re.I), "how"),
    (re.compile(r"\bkahan\b", re.I), "where"),
    (re.compile(r"\bsaala\b", re.I), "damn"),
    (re.compile(r"\bpagal\b", re.I), "crazy"),
    (re.compile(r"\bekdum\b", re.I), "totally"),
    (re.compile(r"\bbilkul\b", re.I), "completely"),
    (re.compile(r"\bkhatam\b", re.I), "finished"),
]

# Tokens that strongly signal untranslated Romanized Hindi (used to penalize non-translated passes)
_UNTRANSLATED_HINDI_TOKENS: set[str] = {
    "kya", "hai", "hain", "nahi", "nahin", "bhai", "yaar", "arey", "arre", "abey",
    "mera", "meri", "tera", "teri", "kar", "raha", "rahi", "rahe", "mein", "toh",
    "bhi", "kyun", "kaise", "kahan", "idhar", "udhar", "chalo", "ruko", "dekho",
    "mar", "gaya", "gayi", "bhaag", "bachao", "matlab", "lekin", "kyunki", "abhi",
    "yeh", "woh", "isko", "usko", "hum", "tum", "aap", "kuch", "bahut", "bohot",
}

_COMMON_ENGLISH_WORDS: set[str] = {
    "i", "you", "he", "she", "it", "we", "they", "the", "a", "an", "is", "are", "was",
    "were", "am", "my", "your", "his", "her", "this", "that", "what", "why", "how",
    "where", "when", "who", "no", "not", "don't", "can't", "won't", "i'm", "it's",
    "let's", "get", "got", "go", "going", "have", "has", "do", "did", "can", "will",
    "on", "in", "to", "for", "of", "me", "him", "here", "there", "just", "so", "too",
    "but", "and", "or", "if", "need", "want", "bro", "man", "god", "dead", "died",
}

# Routine tactical/technical commentary patterns -> normally NOT SFX-eligible unless dramatic!
_ROUTINE_CALLOUT_RE = re.compile(
    r"\b(recording|1080p|1440p|60\s*fps|settings|discord|microphone|mic\b|volume|stream|"
    r"ready\s+up|get\s+ready|commence|loading|inventory|talisman|church|grace|level\s+up|"
    r"attack\s+power|lighting|menu|screen|audio|track|gb\b|storage|file|folder)\b",
    re.I,
)

# High-confidence editorial intent rules: (intent, emotion, sfx_tone, sfx_query, base_intensity, pattern)
_INTENT_RULES: list[tuple[SegmentIntent, str, str, str, float, re.Pattern[str]]] = [
    (
        "funny_fail",
        "funny_fail",
        "fail_death",
        "bruh death fail mission failed oof error",
        0.84,
        re.compile(
            r"\b(i\s+died|i'm\s+dead|im\s+dead|we\s+died|got\s+one-?shot|one-?shotted|"
            r"forgot\s+how\s+the\s+game\s+works|fell\s+off|"
            r"mission\s+failed|i\s+missed|my\s+bad|i'm\s+stuck|door\s+stuck|lagging|"
            r"disconnected|fucked\s+up|screwed\s+up|messed\s+up|rip\b)\b",
            re.I,
        ),
    ),
    (
        "shock_wtf",
        "shock",
        "shock",
        "vine boom shocked surprised huh nani woah wait a minute",
        0.82,
        re.compile(
            r"\b(what\s+the\s+f[\w*]*|wtf\b|what\s+the\s+hell|what\s+was\s+that|"
            r"what\s+is\s+that|wait\s+a\s+minute|no\s+way|excuse\s+me|holy\s+sh[\w*]*|"
            r"oh\s+my\s+god|omg\b|bro\s+what|how\s+did\s+that|why\s+did\s+a)\b",
            re.I,
        ),
    ),
    (
        "boss_panic",
        "panic",
        "tension_warning",
        "oh no help me panic scream alarm run watch out",
        0.80,
        re.compile(
            r"\b(i\s+am\s+grabbed|i'm\s+grabbed|grabbed\s+me|save\s+me|revive\s+me|"
            r"help\s+me|i'm\s+dying|no\s+flasks|one\s+hp|1\s+hp|he's\s+on\s+me|"
            r"run\s+run|watch\s+out|behind\s+you|please\s+no|oh\s+no\b)\b",
            re.I,
        ),
    ),
    (
        "hype_clutch",
        "hype",
        "victory_hype",
        "lets go victory clutch perfect nice headshot ko",
        0.84,
        re.compile(
            r"\b((?:let's|lets)\s+go+(?!\s+(?:to|over|there|here|left|right|up|down|back|in|into|for|get|check|kill|grab|farm|fight|find))\b|"
            r"insane\s+clutch|clutch|we\s+won|we\s+did\s+it|"
            r"he's\s+dead|boss\s+is\s+dead|felled|victory|finally\s+killed|parried|"
            r"no-?hit|destroyed\s+him|so\s+clean|easy\s+clap|headshot)\b",
            re.I,
        ),
    ),
    (
        "genuine_laugh",
        "laugh",
        "funny_absurd",
        "funny laugh lol hehe bruh",
        0.78,
        re.compile(
            r"(\[laughs\]|\bhaha+\b|\bhahaha+\b|\blmao\b|\blmfao\b|\bhehe+\b|\brofl\b)",
            re.I,
        ),
    ),
    (
        "banter_humor",
        "banter",
        "confusion",
        "bruh confusion stupid cartoon funny banter",
        0.72,
        re.compile(
            r"\b(i'm\s+joking|just\s+joking|are\s+you\s+crazy|you\s+stupid|so\s+stupid|"
            r"what\s+are\s+you\s+doing|clown|trolling|scam|skill\s+issue|trippin)\b",
            re.I,
        ),
    ),
]


def _strip_non_latin_noise(text: str) -> tuple[str, bool]:
    """Remove stray non-Latin Whisper script hallucinations (CJK/Hangul/Devanagari/Arabic/combining marks)."""
    out_chars: list[str] = []
    removed = False
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Mc", "Me", "Cf"):
            removed = True
            continue
        code = ord(ch)
        if code < 0x0250 or ch in "‘’“”—–…":
            out_chars.append(ch)
        else:
            removed = True
    cleaned = "".join(out_chars)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, removed


def _collapse_stutter_loops(text: str) -> tuple[str, bool]:
    """Collapse pathological Whisper repetition loops (4+ consecutive identical words/phrases)."""
    modified = False
    collapsed = re.sub(r"\b(\w+)(?:\s+\1){3,}\b", r"\1", text, flags=re.I)
    if collapsed != text:
        modified = True
    collapsed2 = re.sub(
        r"\b((?:\w+\s+){1,3}\w+)(?:[\s,]+\1){3,}\b",
        r"\1",
        collapsed,
        flags=re.I,
    )
    if collapsed2 != collapsed:
        modified = True
    return collapsed2, modified


def build_video_context(
    transcript: TranscriptManifest,
    visual: VisualIntelligenceManifest | None = None,
    source_path: str = "",
) -> tuple[str, str, list[str], GameContextProfile]:
    """Build video/game context summary and domain glossary via GamingContextEngine."""
    profile = build_gaming_context(
        source_path=source_path or transcript.source_path,
        visual=visual,
        sample_texts=[s.text for s in transcript.merged_segments[:100]],
    )
    top_terms = profile.glossary_terms[:14]
    summary = (
        f"Topic/Game: {profile.game_title} (pack={profile.pack_id}). "
        f"Verified {len(transcript.merged_segments)} transcript segments; "
        f"OCR & gaming glossary terms: {', '.join(top_terms) if top_terms else 'general gaming'}."
    )
    return profile.game_title, summary, profile.glossary_terms[:35], profile


def verify_segment_text(
    text: str,
    glossary_terms: list[str] | None = None,
    start: float = 0.0,
    end: float = 0.0,
    game_profile: GameContextProfile | None = None,
) -> tuple[str, bool, list[str]]:
    """Deterministically clean, translate leftover Hinglish slang, and apply GamingContextEngine repairs.

    Returns `(verified_text, should_drop, repair_notes)`.
    """
    notes: list[str] = []
    cur = (text or "").strip()
    if not cur:
        return "", True, ["empty_segment"]

    # 1. Strip stray non-Latin / combining-mark hallucinations
    cur, stripped = _strip_non_latin_noise(cur)
    if stripped:
        notes.append("stripped_non_latin_noise")
    if not cur:
        return "", True, [*notes, "only_non_latin_noise"]

    # 2. Drop known Whisper silence hallucinations (short standalone phrases)
    dur = max(0.0, end - start)
    low_clean = cur.strip().lower()
    if low_clean in _WHISPER_HALLUCINATION_EXACT and (dur <= 2.5 or low_clean in {"...", ".", ",", "mbc", "amara.org"}):
        return "", True, [*notes, "dropped_whisper_silence_hallucination"]

    # 3. Collapse pathological Whisper stutter loops (4+ repeats)
    cur, collapsed = _collapse_stutter_loops(cur)
    if collapsed:
        notes.append("collapsed_stutter_loop")

    # 4. Gaming Terms Context Engine repairs (universal + active game pack + time-anchored OCR)
    eff_profile = game_profile
    if eff_profile is None:
        g_terms = glossary_terms or []
        eff_profile = build_gaming_context(
            source_path="",
            visual=None,
            sample_texts=[*g_terms, cur],
        )
    cur, gaming_notes = apply_gaming_term_repairs(
        cur,
        eff_profile,
        segment_time=0.5 * (start + end) if end > start else None,
    )
    notes.extend(gaming_notes)

    # Also apply OCR-anchored "Commence" repair if glossary_terms passed directly without Nightreign pack
    if glossary_terms and any("commence" in g.lower() for g in glossary_terms):
        new_cur = re.sub(
            r"\bcomments\b(?=\s+(?:the\s+)?(?:expedition|match|run|it|now|isn't|aren't|won't|button))|\b(?:press|click|hit)\s+comments\b",
            lambda m: re.sub(r"comments", "Commence", m.group(0), flags=re.I),
            cur,
            flags=re.I,
        )
        if new_cur != cur:
            cur = new_cur
            notes.append("ocr_glossary:Commence")

    # 5. Residual Hindi/Hinglish phrases -> natural English
    for pat, repl in _HINGLISH_PHRASE_TO_ENGLISH:
        new_cur = pat.sub(repl, cur)
        if new_cur != cur:
            cur = new_cur
            notes.append(f"hinglish_phrase->{repl}")

    # 6. Residual single-word Hindi/Hinglish slang -> natural English
    for pat, repl in _HINGLISH_WORD_TO_ENGLISH:
        new_cur = pat.sub(repl, cur)
        if new_cur != cur:
            cur = new_cur
            notes.append(f"hinglish_word->{repl}")

    # 7. Normalize whitespace, punctuation, and sentence-start capitalization
    cur = re.sub(r"\s+([,.;:!?])", r"\1", cur)
    cur = re.sub(r"\s+", " ", cur).strip()
    if cur and cur[0].isascii() and cur[0].isalpha() and not cur.startswith("["):
        cur = cur[0].upper() + cur[1:]

    if not any(ch.isalnum() for ch in cur):
        return "", True, [*notes, "dropped_punctuation_only"]

    return cur, False, notes


def align_words_to_repaired_text(
    raw_words: list[TranscriptWord],
    repaired_text: str,
    seg_start: float,
    seg_end: float,
) -> list[TranscriptWord]:
    """Align repaired text back onto exact Whisper word timestamps using SequenceMatcher.

    Unchanged words KEEP their exact millisecond Whisper timestamps; only modified/inserted spans
    interpolate strictly inside their local replaced time span (never smearing across pauses!).
    """
    new_tokens = [t for t in repaired_text.strip().split() if t]
    if not new_tokens:
        return []

    if not raw_words:
        span = max(0.12, seg_end - seg_start)
        step = span / len(new_tokens)
        return [
            TranscriptWord(
                word=tok,
                start=round(seg_start + i * step, 4),
                end=round(seg_start + (i + 1) * step, 4),
                probability=0.85,
            )
            for i, tok in enumerate(new_tokens)
        ]

    # Clamp pathological leading-silence word stretches (e.g. a 0.3s word stretched across 4s silence)
    sanitized_raw: list[TranscriptWord] = []
    for w in raw_words:
        s = max(seg_start, w.start)
        e = max(s + 0.03, min(seg_end + 0.05, w.end))
        if (e - s) > 1.6:
            s = max(s, e - 0.55)
        sanitized_raw.append(
            TranscriptWord(word=w.word.strip(), start=round(s, 4), end=round(e, 4), probability=w.probability)
        )

    old_norm = [re.sub(r"[^\w']+", "", w.word).lower() for w in sanitized_raw]
    new_norm = [re.sub(r"[^\w']+", "", t).lower() for t in new_tokens]

    matcher = difflib.SequenceMatcher(None, old_norm, new_norm, autojunk=False)
    aligned: list[TranscriptWord] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                rw = sanitized_raw[i1 + k]
                aligned.append(
                    TranscriptWord(
                        word=new_tokens[j1 + k],
                        start=rw.start,
                        end=rw.end,
                        probability=rw.probability,
                    )
                )
        elif tag in ("replace", "insert"):
            sub_toks = new_tokens[j1:j2]
            if not sub_toks:
                continue
            if i2 > i1:
                local_s = sanitized_raw[i1].start
                local_e = sanitized_raw[i2 - 1].end
                local_p = sum(w.probability for w in sanitized_raw[i1:i2]) / (i2 - i1)
            else:
                prev_e = aligned[-1].end if aligned else seg_start
                next_s = sanitized_raw[i1].start if i1 < len(sanitized_raw) else seg_end
                local_s = prev_e
                local_e = max(local_s + 0.08 * len(sub_toks), min(next_s, local_s + 0.45 * len(sub_toks)))
                local_p = 0.80
            span = max(0.06, local_e - local_s)
            step = span / len(sub_toks)
            for idx, tok in enumerate(sub_toks):
                aligned.append(
                    TranscriptWord(
                        word=tok,
                        start=round(local_s + idx * step, 4),
                        end=round(local_s + (idx + 1) * step, 4),
                        probability=round(local_p, 4),
                    )
                )
        # tag == "delete": removed words are dropped cleanly without shifting neighbors

    return aligned


def _score_pass_candidate(
    seg: TranscriptSegment,
    pass_name: str,
    cleaned_text: str,
    raw_had_non_latin: bool,
    other_cleaned_texts: list[str],
    game_profile: GameContextProfile,
) -> tuple[float, float]:
    """Score one pass's candidate translation for consensus reconciliation.

    Returns `(total_score, max_cross_pass_agreement)`.
    """
    words = re.findall(r"[a-zA-Z']+", cleaned_text.lower())
    if not words:
        return -10.0, 0.0

    # 1. Acoustic word probability
    avg_prob = (
        sum(w.probability for w in seg.words) / len(seg.words)
        if seg.words
        else max(0.2, min(0.95, 1.0 + seg.avg_logprob * 0.4))
    )

    # 2. Cross-pass consensus similarity
    best_agree = 0.0
    if other_cleaned_texts:
        for other in other_cleaned_texts:
            sim = difflib.SequenceMatcher(None, cleaned_text.lower(), other.lower()).ratio()
            best_agree = max(best_agree, sim)

    # 3. Gaming glossary accuracy bonus
    gaming_hits = count_gaming_glossary_hits(cleaned_text, game_profile)
    gaming_bonus = min(0.45, 0.18 * gaming_hits)

    # 4. English fluency vs untranslated Romanized Hindi penalty
    raw_tokens = re.findall(r"[a-zA-Z']+", seg.text.lower())
    hindi_ratio = (
        sum(1 for t in raw_tokens if t in _UNTRANSLATED_HINDI_TOKENS) / max(1, len(raw_tokens))
    )
    en_ratio = sum(1 for t in words if t in _COMMON_ENGLISH_WORDS) / max(1, len(words))

    score = 0.45 * avg_prob + 0.35 * best_agree + gaming_bonus + 0.18 * min(1.0, en_ratio * 2.0)

    # Penalize untranslated Hindi/Hinglish drift (especially from verbatim 'en' pass on Hindi speech!)
    if hindi_ratio >= 0.25:
        score -= 0.40 * min(1.5, hindi_ratio * 2.0)
    if raw_had_non_latin:
        score -= 0.45
    if seg.no_speech_prob > 0.65:
        score -= 0.35
    if seg.compression_ratio > 2.4:
        score -= 0.35

    # Small tie-breaker preference: auto_translate/hindi_translate beat raw verbatim on non-English speech
    if pass_name == "auto_translate":
        score += 0.03
    elif pass_name == "hindi_translate" and hindi_ratio < 0.10 and en_ratio >= 0.30:
        score += 0.05

    return round(score, 4), round(best_agree, 4)


def _is_hallucination_loop(seg: TranscriptSegment, consecutive_same: int) -> bool:
    """Detect pathological Whisper repetition loops that must be purged BEFORE cross-pass clustering."""
    text = (seg.text or "").strip()
    if not text:
        return True
    # 1. CTranslate2/Whisper compression_ratio > 2.4 is a textbook repetition loop (e.g. 'Please, please...' cr=7.73)
    if seg.compression_ratio > 2.4:
        return True
    # 2. Same normalized line repeated 3+ consecutive times inside the same pass (e.g. "I don't know where to go" x3)
    if consecutive_same >= 2:
        return True
    # 3. Single word repeated 4+ times inside one segment (catches loops even if compression_ratio wasn't recorded)
    if re.search(r"\b(\w+)(?:[\s,]+\1){4,}\b", text, re.I):
        return True
    # 4. Giant stretched segment (> 14s) with almost no unique words
    dur = max(0.0, seg.end - seg.start)
    words = re.findall(r"[a-zA-Z0-9']+", text.lower())
    if dur > 14.0 and (len(words) / dur) < 0.45:
        return True
    if len(words) >= 12 and (len(set(words)) / len(words)) < 0.28:
        return True
    return False


def _purge_pass_loops(segments: list[TranscriptSegment]) -> tuple[list[TranscriptSegment], list[tuple[float, float]]]:
    """Remove Whisper repetition-loop segments from a single pass and record their spans."""
    clean: list[TranscriptSegment] = []
    purged_spans: list[tuple[float, float]] = []
    prev_norm = ""
    consec = 0
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        norm = re.sub(r"[^a-z0-9]+", " ", (seg.text or "").lower()).strip()
        if norm and norm == prev_norm:
            consec += 1
        else:
            consec = 0
            prev_norm = norm
        if _is_hallucination_loop(seg, consec):
            purged_spans.append((seg.start, seg.end))
            continue
        clean.append(seg)
    return clean, purged_spans


def reconcile_multipass_segments(
    passes: list[TranscriptPassResult],
    game_profile: GameContextProfile,
) -> tuple[list[TranscriptSegment], dict[str, tuple[str, float]], dict[str, int]]:
    """Reconcile 2–3 Whisper extraction passes into one consistent, non-overlapping English transcript.

    Purges Whisper repetition loops (`compression_ratio > 2.4`, repeated lines) from every pass FIRST
    so one pass's loop can NEVER swallow real dialogue from the other two passes!
    """
    reconciled, pass_meta, win_counts, _ = reconcile_multipass_with_candidates(passes, game_profile)
    return reconciled, pass_meta, win_counts


def reconcile_multipass_with_candidates(
    passes: list[TranscriptPassResult],
    game_profile: GameContextProfile,
) -> tuple[
    list[TranscriptSegment],
    dict[str, tuple[str, float]],
    dict[str, int],
    dict[str, dict[str, str]],
]:
    """Reconcile 2–3 Whisper passes and also return all clean pass readings per utterance for Ollama verification."""
    cleaned_passes: list[tuple[str, list[TranscriptSegment]]] = []
    all_purged_spans: list[tuple[float, float]] = []
    for p in passes:
        if not p.segments:
            continue
        clean_segs, purged = _purge_pass_loops(p.segments)
        all_purged_spans.extend(purged)
        if clean_segs:
            cleaned_passes.append((p.pass_name, clean_segs))

    if not cleaned_passes:
        return [], {}, {}, {}
    if len(cleaned_passes) == 1:
        p_name, segs = cleaned_passes[0]
        meta = {f"{s.start:.2f}:{s.end:.2f}": (p_name, 1.0) for s in segs}
        cands = {f"{s.start:.2f}:{s.end:.2f}": {p_name: s.text} for s in segs}
        return list(segs), meta, {p_name: len(segs)}, cands

    # Collect all clean (loop-free) segments across all passes
    tagged: list[tuple[str, TranscriptSegment]] = []
    for p_name, segs in cleaned_passes:
        for seg in segs:
            tagged.append((p_name, seg))
    tagged.sort(key=lambda item: (item[1].start, item[1].end))

    # Build tight utterance clusters (max span <= 7.0s) so distinct sentences NEVER get swallowed!
    clusters: list[list[tuple[str, TranscriptSegment]]] = []
    for pass_name, seg in tagged:
        placed = False
        if clusters:
            cur_cluster = clusters[-1]
            c_start = min(s.start for _, s in cur_cluster)
            c_end = max(s.end for _, s in cur_cluster)
            overlap = min(seg.end, c_end) - max(seg.start, c_start)
            seg_dur = max(0.15, seg.end - seg.start)
            c_dur = max(0.15, c_end - c_start)
            min_dur = min(seg_dur, c_dur)
            same_pass_present = any(pn == pass_name for pn, _ in cur_cluster)
            if (
                not same_pass_present
                and overlap >= min(0.25, 0.40 * min_dur)
                and (max(c_end, seg.end) - min(c_start, seg.start)) <= 7.5
            ):
                cur_cluster.append((pass_name, seg))
                placed = True
        if not placed:
            clusters.append([(pass_name, seg)])

    reconciled_scored: list[tuple[float, str, float, TranscriptSegment, dict[str, str]]] = []
    win_counts: Counter[str] = Counter()

    for cluster in clusters:
        candidates: list[tuple[str, TranscriptSegment, str, bool]] = []
        for pass_name, seg in cluster:
            _, had_nl = _strip_non_latin_noise(seg.text)
            cleaned, drop, _ = verify_segment_text(
                seg.text,
                start=seg.start,
                end=seg.end,
                game_profile=game_profile,
            )
            if not drop and cleaned:
                candidates.append((pass_name, seg, cleaned, had_nl))

        if not candidates:
            continue

        # Only drop a single-pass segment if it's genuinely low-confidence noise AND no other pass
        # had a purged loop covering that timestamp (so we NEVER throw away real rescued dialogue!).
        distinct_passes = {c[0] for c in candidates}
        if len(distinct_passes) == 1 and len(cleaned_passes) >= 2:
            pn, seg, cleaned, _ = candidates[0]
            other_had_loop = any(ps <= seg.end and pe >= seg.start for ps, pe in all_purged_spans)
            avg_p = (
                sum(w.probability for w in seg.words) / len(seg.words)
                if seg.words
                else 0.5
            )
            if not other_had_loop and (avg_p < 0.38 and seg.no_speech_prob > 0.60):
                continue

        pass_texts_map: dict[str, str] = {}
        for pn, _, cleaned, _ in candidates:
            pass_texts_map[pn] = cleaned

        scored: list[tuple[float, float, str, TranscriptSegment, str]] = []
        for pn, seg, cleaned, had_nl in candidates:
            others = [c[2] for c in candidates if c[0] != pn]
            sc, agree = _score_pass_candidate(
                seg=seg,
                pass_name=pn,
                cleaned_text=cleaned,
                raw_had_non_latin=had_nl,
                other_cleaned_texts=others,
                game_profile=game_profile,
            )
            scored.append((sc, agree, pn, seg, cleaned))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_sc, best_agree, win_pass, win_seg, win_cleaned = scored[0]

        aligned_words = align_words_to_repaired_text(
            raw_words=win_seg.words,
            repaired_text=win_cleaned,
            seg_start=win_seg.start,
            seg_end=win_seg.end,
        )
        final_seg = win_seg.model_copy(
            update={
                "text": win_cleaned,
                "words": aligned_words,
                "language": "en",
            }
        )
        reconciled_scored.append((best_sc, win_pass, best_agree, final_seg, pass_texts_map))

    # Strict post-reconciliation non-overlap deduplication on the same track
    reconciled_scored.sort(key=lambda x: (x[3].start, x[3].end))
    deduped: list[tuple[float, str, float, TranscriptSegment, dict[str, str]]] = []
    for item in reconciled_scored:
        sc, pn, agree, seg, p_map = item
        if not deduped:
            deduped.append(item)
            continue
        prev_sc, prev_pn, prev_agree, prev_seg, prev_map = deduped[-1]
        overlap = min(seg.end, prev_seg.end) - max(seg.start, prev_seg.start)
        min_dur = max(0.15, min(seg.end - seg.start, prev_seg.end - prev_seg.start))
        if overlap >= 0.45 * min_dur or overlap >= 0.65:
            merged_map = {**prev_map, **p_map}
            if sc > prev_sc + 0.05 or (abs(sc - prev_sc) <= 0.05 and len(seg.text) > len(prev_seg.text)):
                deduped[-1] = (sc, pn, agree, seg, merged_map)
            else:
                deduped[-1] = (prev_sc, prev_pn, prev_agree, prev_seg, merged_map)
            continue
        if seg.start < prev_seg.end:
            new_start = round(prev_seg.end + 0.01, 4)
            if new_start < seg.end - 0.05:
                clamped_words = [
                    w.model_copy(update={"start": max(new_start, w.start), "end": max(max(new_start, w.start) + 0.02, w.end)})
                    for w in seg.words
                    if w.end > new_start
                ]
                seg = seg.model_copy(update={"start": new_start, "words": clamped_words})
                item = (sc, pn, agree, seg, p_map)
        deduped.append(item)

    reconciled: list[TranscriptSegment] = []
    pass_meta: dict[str, tuple[str, float]] = {}
    pass_candidates_by_key: dict[str, dict[str, str]] = {}
    for _, pn, agree, seg, p_map in deduped:
        reconciled.append(seg)
        key = f"{seg.start:.2f}:{seg.end:.2f}"
        pass_meta[key] = (pn, agree)
        pass_candidates_by_key[key] = p_map
        win_counts[pn] += 1

    reconciled.sort(key=lambda s: (s.start, s.end))
    return reconciled, pass_meta, dict(win_counts), pass_candidates_by_key


def _detect_youtube_non_speech_expressions(
    segments: list[TranscriptSegment],
    audio: AudioIntelligenceManifest | None,
    transcript: TranscriptManifest,
) -> list[NonSpeechCue]:
    """Detect restrained, high-confidence YouTube-style expressions (`[laughs]`, `[screams]`, `[inaudible]`).

    Strictly gated to avoid spamming expression tags over normal dialogue or mic breathing.
    """
    cues: list[NonSpeechCue] = []
    last_by_type: dict[str, float] = {}

    def _can_emit(ctype: str, start_s: float, min_gap: float) -> bool:
        prev = last_by_type.get(ctype, -999.0)
        return (start_s - prev) >= min_gap

    def _overlapping_speech_words(start_s: float, end_s: float) -> tuple[int, bool, float]:
        words = 0
        has_lex_laugh = False
        probs: list[float] = []
        for seg in segments:
            if seg.end < start_s or seg.start > end_s:
                continue
            if re.search(r"\b(haha|hahaha|lmao|lol|hehe)\b", seg.text, re.I):
                has_lex_laugh = True
            if seg.words:
                for w in seg.words:
                    if start_s <= 0.5 * (w.start + w.end) <= end_s:
                        words += 1
                        probs.append(w.probability)
            else:
                ov = min(seg.end, end_s) - max(seg.start, start_s)
                seg_dur = max(0.2, seg.end - seg.start)
                words += int(round(len(seg.text.split()) * (ov / seg_dur)))
        avg_p = sum(probs) / len(probs) if probs else 1.0
        return words, has_lex_laugh, avg_p

    # 1. High-confidence acoustic [laughs] & [screams] ONLY (strict loudness, zero overlap with normal speech!)
    if audio is not None and audio.merged_events:
        for ev in sorted(audio.merged_events, key=lambda e: e.start_seconds):
            dur = max(0.0, ev.end_seconds - ev.start_seconds)
            if ev.event_type in ("laughter", "group_reaction"):
                # Require genuine loud laugh burst (not rhythmic speech or quiet chuckles)
                if (
                    ev.confidence < 0.80
                    or ev.intensity < 0.78
                    or ev.peak_rms_dbfs < -26.0
                    or dur < 0.70
                    or dur > 4.0
                ):
                    continue
                ov_words, has_lex_laugh, _ = _overlapping_speech_words(ev.start_seconds, ev.end_seconds)
                if ov_words > 0 and not has_lex_laugh:
                    continue
                if not _can_emit("laughs", ev.start_seconds, 25.0):
                    continue
                cue_end = round(min(ev.end_seconds, ev.start_seconds + 1.6), 3)
                cues.append(
                    NonSpeechCue(
                        cue_type="laughs",
                        text="[laughs]",
                        source_start=round(ev.start_seconds, 3),
                        source_end=max(round(ev.start_seconds + 0.6, 3), cue_end),
                        track_index=ev.track_index,
                        speaker_label=ev.speaker_label or "HOST",
                        intensity=ev.intensity,
                        confidence=ev.confidence,
                    )
                )
                last_by_type["laughs"] = cue_end

            elif ev.event_type == "scream" and ev.intensity >= 0.92 and ev.confidence >= 0.85 and dur >= 0.50:
                ov_words, _, _ = _overlapping_speech_words(ev.start_seconds, ev.end_seconds)
                if ov_words >= 2 or not _can_emit("screams", ev.start_seconds, 30.0):
                    continue
                cue_end = round(min(ev.end_seconds, ev.start_seconds + 1.5), 3)
                cues.append(
                    NonSpeechCue(
                        cue_type="screams",
                        text="[screams]",
                        source_start=round(ev.start_seconds, 3),
                        source_end=max(round(ev.start_seconds + 0.6, 3), cue_end),
                        track_index=ev.track_index,
                        speaker_label=ev.speaker_label or "HOST",
                        intensity=ev.intensity,
                        confidence=ev.confidence,
                    )
                )
                last_by_type["screams"] = cue_end

    # 2. Restrained [inaudible]: ONLY when real loud speech (>= -26 dBFS for >= 1.4s) produced 0 words across ALL passes!
    for tr in transcript.tracks:
        vad: VadSummary = tr.vad
        if not vad.speech_intervals:
            continue
        rms_by_halfsec: dict[int, float] = {}
        if audio is not None:
            for atr in audio.tracks:
                if atr.audio_track_index == tr.audio_track_index:
                    for pt in atr.timeline:
                        rms_by_halfsec[int(round(pt.time_seconds * 2))] = pt.rms_dbfs

        for iv in vad.speech_intervals:
            dur = iv.end_seconds - iv.start_seconds
            if dur < 1.4 or dur > 5.0:
                continue
            if any(c.source_start <= iv.end_seconds and c.source_end >= iv.start_seconds for c in cues):
                continue
            ov_words, _, _ = _overlapping_speech_words(iv.start_seconds - 0.3, iv.end_seconds + 0.3)
            if ov_words > 0:
                continue
            # Must be genuinely loud speech on mic (not quiet breathing/clicks)
            peak_rms = -50.0
            if rms_by_halfsec:
                bins = [
                    rms_by_halfsec[b]
                    for b in range(int(iv.start_seconds * 2), int(iv.end_seconds * 2) + 1)
                    if b in rms_by_halfsec
                ]
                if bins:
                    peak_rms = max(bins)
            if peak_rms < -26.0:
                continue
            if _can_emit("inaudible", iv.start_seconds, 45.0):
                cue_end = round(min(iv.end_seconds, iv.start_seconds + 1.4), 3)
                cues.append(
                    NonSpeechCue(
                        cue_type="inaudible",
                        text="[inaudible]",
                        source_start=round(iv.start_seconds, 3),
                        source_end=max(round(iv.start_seconds + 0.7, 3), cue_end),
                        track_index=tr.audio_track_index,
                        speaker_label=tr.speaker_label or "HOST",
                        intensity=0.40,
                        confidence=0.75,
                    )
                )
                last_by_type["inaudible"] = cue_end

    cues.sort(key=lambda c: (c.source_start, c.source_end))
    return cues


def _find_punchline_trigger_time(
    seg: TranscriptSegment,
    match: re.Match[str] | None,
    verified_text: str,
) -> float:
    """Place SFX at the exact trigger-word / end-of-punchline timestamp instead of sentence start!"""
    if seg.words and match is not None:
        # Find the word corresponding to the end of the matched punchline phrase
        match_end_char = match.end()
        prefix_words = len(verified_text[:match_end_char].strip().split())
        idx = min(len(seg.words) - 1, max(0, prefix_words - 1))
        return round(seg.words[idx].end, 3)
    # Default: slightly before the end of the spoken reaction so the SFX lands RIGHT on the payoff beat
    dur = max(0.0, seg.end - seg.start)
    if dur <= 1.2:
        return round(seg.start + 0.65 * dur, 3)
    return round(max(seg.start + 0.3, seg.end - 0.2), 3)


def _classify_segment_intent(
    seg: TranscriptSegment,
    verified_text: str,
    audio_events: list[AcousticEvent],
    non_speech_cues: list[NonSpeechCue],
) -> tuple[SegmentIntent, str, bool, str | None, str, float, float | None, str, bool]:
    """Classify editorial intent, SFX eligibility, and exact punchline trigger time."""
    start, end = seg.start, seg.end
    overlapping_laugh = any(
        c.cue_type == "laughs" and (c.source_start <= end + 0.6 and c.source_end >= start - 0.6)
        for c in non_speech_cues
    )
    overlapping_scream = any(
        ev.event_type == "scream" and ev.intensity >= 0.85 and ev.start_seconds <= end and ev.end_seconds >= start
        for ev in audio_events
    )

    for intent, emotion, tone, query, base_int, pat in _INTENT_RULES:
        m = pat.search(verified_text)
        if m:
            if intent == "banter_humor" and _ROUTINE_CALLOUT_RE.search(verified_text):
                continue
            boosted = min(1.0, base_int + (0.08 if overlapping_scream else 0.0))
            trig_t = _find_punchline_trigger_time(seg, m, verified_text)
            return (
                intent,
                emotion,
                True,
                tone,
                f"{query} {verified_text[:70]}",
                round(boosted, 3),
                trig_t,
                f"Verified {intent}: '{verified_text[:75]}'",
                overlapping_laugh or intent == "genuine_laugh",
            )

    if _ROUTINE_CALLOUT_RE.search(verified_text) and not overlapping_scream:
        return (
            "normal_callout",
            "neutral",
            False,
            None,
            "",
            0.0,
            None,
            "Routine tactical/technical callout (no SFX).",
            overlapping_laugh,
        )

    if overlapping_scream and len(verified_text.split()) <= 10:
        trig_t = _find_punchline_trigger_time(seg, None, verified_text)
        return (
            "boss_panic",
            "panic",
            True,
            "shock",
            f"shocked surprised scream vine boom oh no {verified_text[:50]}",
            0.84,
            trig_t,
            f"High-intensity vocal scream during '{verified_text[:65]}'",
            overlapping_laugh,
        )

    if overlapping_laugh:
        trig_t = _find_punchline_trigger_time(seg, None, verified_text)
        return (
            "genuine_laugh",
            "laugh",
            True,
            "funny_absurd",
            f"funny laugh lol hehe bruh {verified_text[:50]}",
            0.76,
            trig_t,
            f"Verified genuine laughter during '{verified_text[:65]}'",
            True,
        )

    return (
        "normal_callout",
        "neutral",
        False,
        None,
        "",
        0.0,
        None,
        "Normal commentary (no SFX needed).",
        False,
    )


def _apply_llm_verification(
    verified_segments: list[VerifiedSegmentContext],
    game_or_topic: str,
    glossary_terms: list[str],
    provider: LlmProvider,
    batch_size: int = 14,
    focus_spans: list[tuple[float, float]] | None = None,
) -> tuple[list[VerifiedSegmentContext], list[str], int]:
    """Batched local Ollama / cloud LLM 3-pass consensus reconciliation & editorial intent verification.

    Shows the LLM ALL 3 clean Whisper pass candidates (`pass_candidates`) plus the game glossary so it
    produces genuinely fluent, gaming-accurate English subtitles with proper sentence punctuation and
    context-aware SFX intent classification.
    """
    import json as _json

    warnings: list[str] = []
    valid_intents: set[str] = {
        "funny_fail",
        "shock_wtf",
        "hype_clutch",
        "genuine_laugh",
        "boss_panic",
        "banter_humor",
        "normal_callout",
    }
    intent_to_tone = {
        "funny_fail": "fail_death",
        "shock_wtf": "shock",
        "hype_clutch": "victory_hype",
        "genuine_laugh": "funny_absurd",
        "boss_panic": "tension_warning",
        "banter_humor": "confusion",
        "normal_callout": None,
    }

    system_prompt = (
        "You are an expert YouTube Gaming Subtitle Editor and Bilingual Hindi-to-English Translator. "
        "For each segment, you are given up to 3 automatic speech-to-text pass readings (`passes`) of the SAME spoken moment "
        "(auto_translate, hindi_translate, en_gaming_verbatim) plus a `draft` and the game's Glossary. "
        "Rules:\n"
        "1. Pick or merge the cleanest, most natural English translation of what the player actually said.\n"
        "2. Fix mistranslated Hindi slang and misheard gaming terms using the Glossary (e.g. 'comments'->'Commence', "
        "'single star'->'single staff', 'steeping'->'TPing', 'night rain'->'Nightreign', 'blackknife'->'Black Knife').\n"
        "3. Add clean sentence punctuation (periods, question marks, exclamation marks) to differentiate separate sentences.\n"
        "4. NEVER invent dialogue, NEVER output '[inaudible]' or '[laughs]' inside verified_text, and keep roughly the same length as the spoken line.\n"
        "5. Classify `intent` strictly: normal gameplay callouts MUST be 'normal_callout' with sfx_eligible=false. "
        "Only real funny fails ('funny_fail'), WTF shocks ('shock_wtf'), boss panic ('boss_panic'), big clutches ('hype_clutch'), "
        "or funny roasts ('banter_humor') get sfx_eligible=true.\n"
        "Return strict JSON: {\"segments\": [{\"id\": str, \"text\": str, \"intent\": str, \"sfx\": bool, \"query\": str}]}."
    )

    updated = list(verified_segments)
    idx_by_id = {seg.segment_id: i for i, seg in enumerate(updated)}
    active = [seg for seg in updated if not seg.was_dropped]
    if focus_spans:
        active = [
            seg
            for seg in active
            if any(fs <= seg.end and fe >= seg.start for fs, fe in focus_spans)
        ]

    llm_refined_count = 0
    total_batches = (len(active) + batch_size - 1) // batch_size

    for b_idx, start_i in enumerate(range(0, len(active), batch_size), start=1):
        batch = active[start_i : start_i + batch_size]
        prev_context = [s.verified_text for s in active[max(0, start_i - 2) : start_i]]
        payload = [
            {
                "id": s.segment_id,
                "t": f"{s.start:.1f}-{s.end:.1f}s",
                "draft": s.verified_text,
                "passes": s.pass_candidates or {"draft": s.verified_text},
            }
            for s in batch
        ]
        user_prompt = (
            f"Game: {game_or_topic}\n"
            f"Glossary: {', '.join(glossary_terms[:24])}\n"
            + (f"Previous lines: {' | '.join(prev_context)}\n" if prev_context else "")
            + f"Segments:\n{_json.dumps(payload, ensure_ascii=False)}\n"
            "Return JSON with exact 'id' keys."
        )
        try:
            logger.info(
                "LLM Subtitle Verifier [%s/%s] batch %d/%d (%d segments)...",
                provider.name,
                provider.model,
                b_idx,
                total_batches,
                len(batch),
            )
            resp = provider.generate_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.1)
            rows = resp.parsed_json.get("segments")
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                sid = str(row.get("id") or row.get("segment_id") or "")
                if sid not in idx_by_id:
                    continue
                pos = idx_by_id[sid]
                orig = updated[pos]
                cand_txt = str(row.get("text") or row.get("verified_text") or "").strip()

                # Strict anti-hallucination guardrail: reject empty, bracketed-tag-only, or wildly inflated outputs
                max_ref_len = max(
                    [len(orig.verified_text)] + [len(v) for v in orig.pass_candidates.values()]
                )
                if (
                    not cand_txt
                    or (cand_txt.startswith("[") and cand_txt.endswith("]"))
                    or len(cand_txt) > max(40, int(max_ref_len * 2.2))
                ):
                    new_txt = orig.verified_text
                else:
                    # Clean any stray non-Latin artifacts the LLM might echo
                    cleaned_llm, _ = _strip_non_latin_noise(cand_txt)
                    new_txt = cleaned_llm or orig.verified_text

                new_intent_raw = str(row.get("intent") or orig.intent).strip().lower()
                new_intent: SegmentIntent = (
                    new_intent_raw if new_intent_raw in valid_intents else orig.intent  # type: ignore[assignment]
                )
                sfx_elig = bool(row.get("sfx", row.get("sfx_eligible", orig.sfx_eligible)))
                if new_intent == "normal_callout" or _ROUTINE_CALLOUT_RE.search(new_txt):
                    sfx_elig = False
                    if new_intent != "shock_wtf":
                        new_intent = "normal_callout"
                sfx_q = str(row.get("query") or row.get("sfx_query") or orig.sfx_query).strip()
                notes = list(orig.repair_notes)
                if new_txt != orig.verified_text:
                    notes.append(f"llm_verified:{provider.name}/{provider.model}")
                    llm_refined_count += 1
                updated[pos] = orig.model_copy(
                    update={
                        "verified_text": new_txt,
                        "was_modified": orig.was_modified or (new_txt != orig.original_text),
                        "repair_notes": notes,
                        "intent": new_intent,
                        "sfx_eligible": sfx_elig,
                        "sfx_tone": intent_to_tone.get(new_intent) if sfx_elig else None,
                        "sfx_query": (sfx_q or new_txt[:70]) if sfx_elig else "",
                        "sfx_intensity": max(orig.sfx_intensity, 0.78) if sfx_elig else 0.0,
                        "sfx_trigger_time": orig.sfx_trigger_time or round(max(orig.start + 0.2, orig.end - 0.15), 3),
                        "context_note": f"LLM verified ({provider.model}): {new_intent}",
                    }
                )
        except LlmError as exc:
            warnings.append(f"LLM subtitle verification batch {b_idx}/{total_batches} fell back to deterministic: {exc}")
            # Continue remaining batches if transient, break if connection dead
            if "Network error" in str(exc) or "not reachable" in str(exc):
                break

    return updated, warnings, llm_refined_count


def verify_transcript_context(
    transcript: TranscriptManifest,
    audio: AudioIntelligenceManifest | None = None,
    visual: VisualIntelligenceManifest | None = None,
    llm_provider: LlmProvider | None = None,
    llm_batch_size: int = 14,
    focus_spans: list[tuple[float, float]] | None = None,
) -> VerifiedTranscriptReport:
    """Run SubtitleVerifierAgent: loop-free 3-pass reconciliation + GamingContextEngine + local Ollama + restrained expressions."""
    t0 = time.perf_counter()
    warnings: list[str] = []

    game_or_topic, context_summary, glossary_terms, game_profile = build_video_context(
        transcript=transcript,
        visual=visual,
        source_path=transcript.source_path,
    )

    pass_meta_by_key: dict[str, tuple[str, float]] = {}
    pass_candidates_by_key: dict[str, dict[str, str]] = {}
    pass_selection_counts: Counter[str] = Counter()
    max_passes = 1
    reconciled_segments: list[TranscriptSegment] = []

    has_multipass = any(len(tr.extraction_passes) >= 2 for tr in transcript.tracks)
    if has_multipass:
        for tr in transcript.tracks:
            max_passes = max(max_passes, len(tr.extraction_passes))
            if len(tr.extraction_passes) >= 2:
                rec_segs, p_meta, w_counts, p_cands = reconcile_multipass_with_candidates(
                    tr.extraction_passes, game_profile
                )
                reconciled_segments.extend(rec_segs)
                pass_meta_by_key.update(p_meta)
                pass_candidates_by_key.update(p_cands)
                pass_selection_counts.update(w_counts)
            else:
                reconciled_segments.extend(tr.segments)
        reconciled_segments.sort(key=lambda s: (s.start, s.end, s.track_index))
        raw_segments = [
            seg.model_copy(update={"segment_id": f"S{i:04d}"})
            for i, seg in enumerate(reconciled_segments, start=1)
        ]
    else:
        raw_segments = sorted(transcript.merged_segments, key=lambda s: (s.start, s.end))

    non_speech_cues = _detect_youtube_non_speech_expressions(raw_segments, audio, transcript)
    audio_events = audio.merged_events if audio is not None else []

    verified_segments: list[VerifiedSegmentContext] = []
    dropped_count = 0
    repairs_applied = 0

    for seg in raw_segments:
        cleaned_txt, should_drop, notes = verify_segment_text(
            text=seg.text,
            glossary_terms=glossary_terms,
            start=seg.start,
            end=seg.end,
            game_profile=game_profile,
        )
        seg_key = f"{seg.start:.2f}:{seg.end:.2f}"
        win_pass, agree_score = pass_meta_by_key.get(seg_key, ("pass_1", 1.0))
        cand_map = pass_candidates_by_key.get(seg_key, {win_pass: cleaned_txt} if cleaned_txt else {})

        if should_drop:
            dropped_count += 1
            verified_segments.append(
                VerifiedSegmentContext(
                    segment_id=seg.segment_id,
                    track_index=seg.track_index,
                    speaker_label=seg.speaker_label or "HOST",
                    start=seg.start,
                    end=seg.end,
                    original_text=seg.text,
                    verified_text="",
                    pass_candidates=cand_map,
                    was_modified=True,
                    was_dropped=True,
                    winning_pass=win_pass,
                    pass_agreement_score=agree_score,
                    repair_notes=notes,
                    intent="normal_callout",
                    sfx_eligible=False,
                    context_note="Dropped hallucination/noise segment.",
                )
            )
            continue

        was_mod = cleaned_txt != seg.text.strip()
        if was_mod:
            repairs_applied += 1

        intent, emotion, sfx_elig, sfx_tone, sfx_q, sfx_int, trig_t, ctx_note, has_laugh = (
            _classify_segment_intent(
                seg=seg,
                verified_text=cleaned_txt,
                audio_events=audio_events,
                non_speech_cues=non_speech_cues,
            )
        )
        verified_segments.append(
            VerifiedSegmentContext(
                segment_id=seg.segment_id,
                track_index=seg.track_index,
                speaker_label=seg.speaker_label or "HOST",
                start=seg.start,
                end=seg.end,
                original_text=seg.text,
                verified_text=cleaned_txt,
                pass_candidates=cand_map,
                was_modified=was_mod,
                was_dropped=False,
                winning_pass=win_pass,
                pass_agreement_score=agree_score,
                repair_notes=notes,
                intent=intent,
                emotion=emotion,
                sfx_eligible=sfx_elig,
                sfx_tone=sfx_tone,
                sfx_query=sfx_q,
                sfx_intensity=sfx_int,
                sfx_trigger_time=trig_t,
                context_note=ctx_note,
                has_laugh_cue=has_laugh,
            )
        )

    verifier_mode = "deterministic"
    llm_name: str | None = None
    llm_model: str | None = None
    if llm_provider is not None:
        verified_segments, llm_warnings, llm_refined = _apply_llm_verification(
            verified_segments=verified_segments,
            game_or_topic=game_or_topic,
            glossary_terms=glossary_terms,
            provider=llm_provider,
            batch_size=llm_batch_size,
            focus_spans=focus_spans,
        )
        warnings.extend(llm_warnings)
        repairs_applied += llm_refined
        verifier_mode = "llm_assisted"
        llm_name = llm_provider.name
        llm_model = llm_provider.model

    active_count = sum(1 for s in verified_segments if not s.was_dropped)
    sfx_elig_count = sum(1 for s in verified_segments if not s.was_dropped and s.sfx_eligible)
    expr_counts = dict(Counter(c.cue_type for c in non_speech_cues))

    return VerifiedTranscriptReport(
        created_at=datetime.now(timezone.utc).isoformat(),
        media_id=transcript.media_id,
        source_path=transcript.source_path,
        verifier_mode=verifier_mode,  # type: ignore[arg-type]
        llm_provider=llm_name,
        llm_model=llm_model,
        game_or_topic=game_or_topic,
        game_pack_id=game_profile.pack_id,
        context_summary=context_summary,
        glossary_terms=glossary_terms,
        extraction_passes_reconciled=max(max_passes, transcript.extraction_passes_count),
        pass_selection_counts=dict(pass_selection_counts),
        total_segments=len(raw_segments),
        verified_segments_count=active_count,
        dropped_hallucination_count=dropped_count,
        repairs_applied=repairs_applied,
        laughs_injected=expr_counts.get("laughs", 0),
        expressions_injected=expr_counts,
        sfx_eligible_count=sfx_elig_count,
        segments=verified_segments,
        non_speech_cues=non_speech_cues,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        cache_dir=transcript.cache_dir,
        cache_hit=False,
        warnings=warnings,
    )
