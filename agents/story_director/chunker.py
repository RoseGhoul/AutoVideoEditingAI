"""Hierarchical VOD chunking and indexed-ID prompt construction for Phase 6 Story Director."""

from __future__ import annotations

import math

from schemas.phase5 import EditingProfile, MultimodalFusionManifest
from schemas.phase6 import StoryChunkSummary


def build_story_chunks(
    fusion: MultimodalFusionManifest,
    chunk_minutes: float = 10.0,
) -> list[StoryChunkSummary]:
    """Partition a recording (up to multi-hour VODs) into compact narrative chunks."""
    duration = max(fusion.duration_seconds, 0.1)
    chunk_sec = max(60.0, chunk_minutes * 60.0)
    n_chunks = max(1, int(math.ceil(duration / chunk_sec)))

    chunks: list[StoryChunkSummary] = []
    for i in range(n_chunks):
        c_start = round(i * chunk_sec, 3)
        c_end = round(min(duration, (i + 1) * chunk_sec), 3)
        c_span = max(0.1, c_end - c_start)

        cands = [
            c
            for c in fusion.candidates
            if c.end_seconds > c_start and c.start_seconds < c_end
        ]
        trims = [
            t
            for t in fusion.trim_candidates
            if t.end_seconds > c_start and t.start_seconds < c_end
        ]

        kept_overlap = sum(
            max(0.0, min(c_end, c.end_seconds) - max(c_start, c.start_seconds))
            for c in cands
        )
        density = round(min(1.0, kept_overlap / c_span), 4)

        top_snippets = [c.transcript_excerpt[:80] for c in cands[:2] if c.transcript_excerpt]
        summary_bits = [
            f"{len(cands)} candidate(s), {len(trims)} trim zone(s), density={density:.2f}"
        ]
        if top_snippets:
            summary_bits.append("quotes: " + " | ".join(top_snippets))

        chunks.append(
            StoryChunkSummary(
                chunk_index=i + 1,
                start_seconds=c_start,
                end_seconds=c_end,
                candidate_ids=[c.candidate_id for c in cands],
                trim_ids=[t.trim_id for t in trims],
                highlight_density=density,
                summary="; ".join(summary_bits),
            )
        )
    return chunks


def format_director_prompt(
    fusion: MultimodalFusionManifest,
    profile: EditingProfile,
    chunks: list[StoryChunkSummary],
    target_duration_seconds: float | None = None,
    user_instruction: str = "",
) -> tuple[str, str]:
    """Build compact, indexed system & user prompts (LLM selects IDs, never raw frame math)."""
    system_prompt = (
        "You are an expert AI Video Story Director planning an edit for DaVinci Resolve Studio. "
        "Your job is to preserve narrative continuity, setups, action, payoffs, immersion, and tutorial clarity. "
        "NEVER invent timestamps or frame numbers. Reference ONLY the provided `source_ref_id` IDs "
        "(e.g., H0001, T0001). Respect `do_not_fragment=true` arcs unless the user explicitly asks to cut them.\n"
        "Respond strictly with valid JSON matching this schema:\n"
        "{\n"
        '  "narrative_summary": "1-3 sentence editorial vision for this video",\n'
        '  "decisions": [\n'
        "    {\n"
        '      "source_ref_id": "H0001",\n'
        '      "decision": "keep" | "shorten" | "remove" | "review",\n'
        '      "beat_role": "hook" | "setup" | "action" | "payoff" | "transition" | "explanation" | "climax" | "outro" | "downtime" | "filler",\n'
        '      "shorten_ratio": 0.7,\n'
        '      "reason": "concise editorial justification"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    lines = [
        f"Profile: {profile.name} ({profile.display_name}) | pacing_style={profile.pacing_style}",
        f"Guardrails: min_shot={profile.min_shot_duration_seconds}s, max_cuts_per_min={profile.max_cuts_per_minute}, bridge_gap={profile.bridge_gap_seconds}s",
        f"Source Duration: {fusion.duration_seconds:.1f}s ({fusion.duration_seconds / 60.0:.2f} min)",
        f"Target Output Duration: {f'{target_duration_seconds:.1f}s' if target_duration_seconds else 'Natural profile duration'}",
    ]
    if user_instruction.strip():
        lines.append(f"User Instruction: {user_instruction.strip()}")

    lines.append("\nHierarchical Timeline Chunks:")
    for ch in chunks:
        lines.append(
            f"  Chunk {ch.chunk_index} ({ch.start_seconds:.1f}s-{ch.end_seconds:.1f}s): {ch.summary}"
        )

    lines.append("\nIndexed Candidate Highlights (chronological):")
    for c in sorted(fusion.candidates, key=lambda x: x.start_seconds)[:60]:
        prot = " [DO_NOT_FRAGMENT]" if c.do_not_fragment else ""
        excerpt = f' | text="{c.transcript_excerpt[:140]}"' if c.transcript_excerpt else ""
        lines.append(
            f"  - {c.candidate_id} | {c.start_seconds:.1f}s-{c.end_seconds:.1f}s ({c.duration_seconds:.1f}s) "
            f"| rank={c.rank} score={c.score:.2f} conf={c.confidence:.2f}{prot} "
            f"| why={c.explanation}{excerpt}"
        )

    if fusion.trim_candidates:
        lines.append("\nIndexed Downtime / Trim Candidates:")
        for t in fusion.trim_candidates[:30]:
            lines.append(
                f"  - {t.trim_id} | {t.start_seconds:.1f}s-{t.end_seconds:.1f}s ({t.duration_seconds:.1f}s) "
                f"| conf={t.confidence:.2f} | {t.reason}"
            )

    return system_prompt, "\n".join(lines)
