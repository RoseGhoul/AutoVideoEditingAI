"""Markdown report generator for Phase 11 Quality Assurance & Self-Correction."""

from __future__ import annotations

from pathlib import Path

from schemas.phase11 import QualityAuditManifest


def render_audit_report_markdown(manifest: QualityAuditManifest, output_path: Path) -> Path:
    """Write a concise, reviewable Markdown QA Audit & Self-Correction Report."""
    lines = [
        f"# Quality Assurance & Self-Correction Report — `{manifest.media_id}`",
        "",
        f"- **Created**: {manifest.created_at}",
        f"- **Source**: `{manifest.source_path}`",
        f"- **Profile / Preset**: `{manifest.profile_name}` / `{manifest.preset_name}`",
        f"- **Status**: **{'PASSED' if manifest.passed else 'NEEDS REVIEW'}**",
        f"- **Quality Score**: `{manifest.initial_quality_score:.1f}` → **`{manifest.final_quality_score:.1f}` / 100.0** ({manifest.iterations_run} correction iteration(s))",
        f"- **Auto-Fix Actions Applied**: `{len(manifest.corrective_actions)}`",
        f"- **Human Review Queue**: `{len(manifest.human_review_items)}` item(s)",
        "",
        "## Iteration Progression",
        "",
        "| Iteration | Score | Critical | High | Medium | Low | Fixes Applied |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for h in manifest.iteration_history:
        lines.append(
            f"| {h.iteration} | {h.quality_score:.1f} | {h.critical_count} | {h.high_count} | {h.medium_count} | {h.low_count} | {h.actions_applied} |"
        )

    if manifest.corrective_actions:
        lines.extend(["", "## Applied Corrective Actions", ""])
        for a in manifest.corrective_actions:
            lines.append(
                f"- **[{a.action_id}]** `{a.action_type}` on `{a.target_id}` — {a.reason}"
            )

    if manifest.remaining_findings:
        lines.extend(["", "## Remaining Findings", ""])
        for f in manifest.remaining_findings:
            lines.append(
                f"- **[{f.severity.upper()}]** `{f.category}` (`{f.target_id}` @{f.output_time_seconds:.2f}s): {f.description}"
            )
    else:
        lines.extend(["", "## Remaining Findings", "", "None — all automated QA checks passed cleanly."])

    if manifest.human_review_items:
        lines.extend(["", "## Human Review Queue (Low-Confidence Decisions)", ""])
        for r in manifest.human_review_items[:15]:
            lines.append(
                f"- **[{r.review_id}]** `{r.target_id}` @{r.output_time_seconds:.1f}s (conf={r.confidence:.2f}): "
                f"{r.prompt_question} *(Recommended: {r.recommended_choice})*"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
