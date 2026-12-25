"""Cached pipeline entry point for the Subtitle Verifier Agent (with automatic local Ollama support)."""

from __future__ import annotations

import logging
from pathlib import Path

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from agents.subtitle_verifier.verifier import verify_transcript_context
from agents.transcript_analyst.pipeline import transcribe_media
from agents.visual_analyst.pipeline import analyze_visual_intelligence
from core.config import AppConfig
from integrations.llm.providers import create_llm_provider, probe_ollama
from schemas.phase2 import TranscriptManifest
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase4 import VisualIntelligenceManifest
from schemas.phase8 import VerifiedTranscriptReport

logger = logging.getLogger("ave.subtitle_verifier.pipeline")


def verified_context_cache_path(media_cache_dir: Path) -> Path:
    return media_cache_dir / "verified_transcript_context.json"


def _resolve_verifier_provider(
    config: AppConfig,
    provider_override: str | None = None,
    model_override: str | None = None,
):
    """Resolve the LLM provider for SubtitleVerifierAgent ('auto' uses local Ollama when reachable)."""
    req_provider = (provider_override or config.subtitle_verifier.provider or "auto").strip().lower()
    req_model = (model_override or config.subtitle_verifier.model or config.story_director.ollama_default_model).strip()

    if req_provider == "auto":
        status = probe_ollama(config.story_director.ollama_base_url, timeout_seconds=2)
        if status.running and status.models:
            req_provider = "ollama"
            logger.info(
                "SubtitleVerifierAgent auto-connected to local Ollama (%s, models=%s)",
                status.base_url,
                status.models,
            )
        else:
            return None, None

    verifier_sd_cfg = config.story_director.model_copy(
        update={
            "provider": req_provider if req_provider in ("offline", "ollama", "gemini", "openai", "anthropic") else "offline",
            "model": req_model,
            "timeout_seconds": config.subtitle_verifier.timeout_seconds,
        }
    )
    return create_llm_provider(
        cfg=verifier_sd_cfg,
        privacy_mode=config.privacy.data_egress_mode,
        provider_override=req_provider,
        model_override=req_model,
    )


def verify_transcript_pipeline(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    transcript_override: TranscriptManifest | None = None,
    audio_override: AudioIntelligenceManifest | None = None,
    visual_override: VisualIntelligenceManifest | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    focus_spans: list[tuple[float, float]] | None = None,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> VerifiedTranscriptReport:
    """Load or build the verified English transcript + editorial context report for Phase 8 & 9."""
    transcript = transcript_override or transcribe_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )

    media_cache_dir = Path(transcript.cache_dir)
    cache_file = verified_context_cache_path(media_cache_dir)

    if not force and cache_file.is_file():
        try:
            cached = VerifiedTranscriptReport.model_validate_json(
                cache_file.read_text(encoding="utf-8")
            )
            if (
                cached.media_id == transcript.media_id
                and cached.total_segments == len(transcript.merged_segments)
                and cached.extraction_passes_reconciled == transcript.extraction_passes_count
            ):
                logger.info(
                    "Subtitle verifier cache hit for media_id=%s (mode=%s)",
                    cached.media_id,
                    cached.verifier_mode,
                )
                return cached.model_copy(update={"cache_hit": True})
        except Exception:
            pass

    audio = audio_override
    if audio is None:
        try:
            audio = analyze_audio_intelligence(
                source_path=source_path,
                config=config,
                project_root=project_root,
                track_role_overrides=track_role_overrides,
                force=False,
            )
        except Exception as exc:
            logger.warning("Audio intelligence unavailable for subtitle verification: %s", exc)

    visual = visual_override
    if visual is None:
        try:
            visual = analyze_visual_intelligence(
                source_path=source_path,
                config=config,
                project_root=project_root,
                ocr_enabled=ocr_enabled,
                force=False,
            )
        except Exception as exc:
            logger.warning("Visual OCR context unavailable for subtitle verification: %s", exc)

    llm_provider, fallback_notice = _resolve_verifier_provider(
        config=config,
        provider_override=provider_override,
        model_override=model_override,
    )

    report = verify_transcript_context(
        transcript=transcript,
        audio=audio,
        visual=visual,
        llm_provider=llm_provider,
        llm_batch_size=config.subtitle_verifier.batch_size,
        focus_spans=focus_spans,
    )
    if fallback_notice:
        report = report.model_copy(update={"warnings": [*report.warnings, fallback_notice]})

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Subtitle verification complete: topic=%r mode=%s(%s) verified=%d/%d dropped=%d repairs=%d expr=%s sfx_eligible=%d",
        report.game_or_topic,
        report.verifier_mode,
        report.llm_model or "deterministic",
        report.verified_segments_count,
        report.total_segments,
        report.dropped_hallucination_count,
        report.repairs_applied,
        report.expressions_injected,
        report.sfx_eligible_count,
    )
    return report
