"""Subtitle Verifier Agent: 3-pass consensus reconciliation, Gaming Context Engine, YouTube-style expressions, and SFX intent."""

from agents.subtitle_verifier.gaming_context import (
    GameContextProfile,
    apply_gaming_term_repairs,
    build_gaming_context,
    build_whisper_gaming_prompt,
)
from agents.subtitle_verifier.verifier import (
    align_words_to_repaired_text,
    build_video_context,
    reconcile_multipass_segments,
    verify_segment_text,
    verify_transcript_context,
)

__all__ = [
    "GameContextProfile",
    "align_words_to_repaired_text",
    "apply_gaming_term_repairs",
    "build_gaming_context",
    "build_video_context",
    "build_whisper_gaming_prompt",
    "reconcile_multipass_segments",
    "verify_segment_text",
    "verify_transcript_context",
]
