"""Privacy-gated optional Vision-Language Model (VLM) keyframe analysis interface."""

from __future__ import annotations

from typing import Protocol

from schemas.phase4 import KeyframeReference, VlmAnalysisSummary


class VlmProvider(Protocol):
    """Model-agnostic protocol for optional cloud/local VLM keyframe analysis."""

    name: str

    def analyze_keyframes(self, keyframes: list[KeyframeReference]) -> list[str]:
        ...


def evaluate_vlm_keyframes(
    keyframes: list[KeyframeReference],
    data_egress_mode: str,
    provider: VlmProvider | None = None,
) -> VlmAnalysisSummary:
    """Enforce privacy policy before invoking any optional VLM provider on selective keyframes."""
    if data_egress_mode != "transcript_and_keyframes":
        return VlmAnalysisSummary(
            attempted=False,
            provider=provider.name if provider else None,
            keyframes_sent=0,
            skipped_reason=(
                f"Blocked by privacy policy (data_egress_mode='{data_egress_mode}'). "
                "Set privacy.data_egress_mode='transcript_and_keyframes' to enable VLM analysis."
            ),
        )

    if provider is None:
        return VlmAnalysisSummary(
            attempted=False,
            provider=None,
            keyframes_sent=0,
            skipped_reason="No VLM provider configured (optional in Phase 4; wired in Phase 6).",
        )

    if not keyframes:
        return VlmAnalysisSummary(
            attempted=False,
            provider=provider.name,
            keyframes_sent=0,
            skipped_reason="No keyframes extracted for VLM inspection.",
        )

    notes = provider.analyze_keyframes(keyframes)
    return VlmAnalysisSummary(
        attempted=True,
        provider=provider.name,
        keyframes_sent=len(keyframes),
        skipped_reason=None,
        notes=notes,
    )
