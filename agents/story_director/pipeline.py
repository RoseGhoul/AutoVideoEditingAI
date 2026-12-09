"""End-to-end Phase 6 AI Story Director pipeline with caching and safe LLM fallback."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from agents.story_director.chunker import format_director_prompt
from agents.story_director.director import (
    apply_llm_editorial_response,
    build_offline_editorial_plan,
)
from core.config import AppConfig
from core.highlight_scorer import run_multimodal_fusion
from core.profile_loader import load_editing_profile
from integrations.llm.base import LlmError, LlmProvider
from integrations.llm.providers import create_llm_provider
from schemas.phase5 import MultimodalFusionManifest
from schemas.phase6 import EditorialPlanManifest

logger = logging.getLogger("ave.story.pipeline")


def editorial_plan_cache_path(media_cache_dir: Path, profile_name: str) -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip().lower())
    return media_cache_dir / f"editorial_plan_{safe_name}.json"


def load_cached_editorial_plan(
    media_cache_dir: Path,
    expected_media_id: str,
    expected_profile_name: str,
    expected_provider: str | None,
    expected_target_duration: float | None,
    expected_instruction: str,
) -> EditorialPlanManifest | None:
    path = editorial_plan_cache_path(media_cache_dir, expected_profile_name)
    if not path.is_file():
        return None
    try:
        plan = EditorialPlanManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    exp_mode = "offline_deterministic" if (not expected_provider or expected_provider == "offline") else "llm_assisted"
    if (
        plan.media_id != expected_media_id
        or plan.profile_name != expected_profile_name
        or plan.director_mode != exp_mode
        or plan.target_duration_seconds != expected_target_duration
        or plan.user_instruction != expected_instruction
    ):
        return None
    if exp_mode == "llm_assisted" and plan.llm_provider != expected_provider:
        return None
    return plan.model_copy(update={"cache_hit": True})


def save_editorial_plan(plan: EditorialPlanManifest) -> Path:
    out = editorial_plan_cache_path(Path(plan.cache_dir), plan.profile_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return out


def direct_story(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    profile_name: str = "gameplay",
    fusion_manifest: MultimodalFusionManifest | None = None,
    target_duration_seconds: float | None = None,
    user_instruction: str = "",
    provider_override: str | None = None,
    model_override: str | None = None,
    llm_provider_instance: LlmProvider | None = None,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> EditorialPlanManifest:
    """Produce a structured, explainable Phase 6 EditorialPlanManifest."""
    profile = load_editing_profile(profile_name, project_root)
    fusion = fusion_manifest or run_multimodal_fusion(
        source_path=source_path,
        config=config,
        project_root=project_root,
        profile_name=profile.name,
        ocr_enabled=ocr_enabled,
        track_role_overrides=track_role_overrides,
        force=False,
    )

    eff_provider_name = (
        llm_provider_instance.name
        if llm_provider_instance is not None
        else (provider_override or config.story_director.provider or "offline").strip().lower()
    )
    cleaned_instruction = (user_instruction or "").strip()
    media_cache_dir = Path(fusion.cache_dir)

    if not force:
        cached = load_cached_editorial_plan(
            media_cache_dir=media_cache_dir,
            expected_media_id=fusion.media_id,
            expected_profile_name=profile.name,
            expected_provider=eff_provider_name,
            expected_target_duration=target_duration_seconds,
            expected_instruction=cleaned_instruction,
        )
        if cached is not None:
            logger.info("Editorial plan cache hit for media_id=%s (profile=%s)", cached.media_id, profile.name)
            return cached

    t0 = time.perf_counter()
    # Always build the deterministic baseline plan first so fallback is guaranteed safe
    offline_plan = build_offline_editorial_plan(
        fusion=fusion,
        profile=profile,
        target_duration_seconds=target_duration_seconds,
        user_instruction=cleaned_instruction,
        chunk_minutes=config.story_director.chunk_minutes,
        review_confidence_threshold=config.story_director.review_confidence_threshold,
    )

    provider: LlmProvider | None = llm_provider_instance
    fallback_notice: str | None = None
    if provider is None:
        provider, fallback_notice = create_llm_provider(
            cfg=config.story_director,
            privacy_mode=config.privacy.data_egress_mode,
            provider_override=provider_override,
            model_override=model_override,
        )

    final_plan = offline_plan
    if fallback_notice:
        logger.warning(fallback_notice)
        final_plan = offline_plan.model_copy(
            update={"warnings": [*offline_plan.warnings, fallback_notice]}
        )
    elif provider is not None:
        logger.info(
            "Running LLM-assisted Story Director via %s (%s)...",
            provider.name,
            provider.model,
        )
        sys_prompt, usr_prompt = format_director_prompt(
            fusion=fusion,
            profile=profile,
            chunks=offline_plan.chunk_summaries,
            target_duration_seconds=target_duration_seconds,
            user_instruction=cleaned_instruction,
        )
        try:
            response = provider.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                temperature=config.story_director.temperature,
            )
            final_plan = apply_llm_editorial_response(
                offline_plan=offline_plan,
                llm_payload=response.parsed_json,
                fusion=fusion,
                profile=profile,
                provider_name=response.provider,
                model_name=response.model,
                target_duration_seconds=target_duration_seconds,
                user_instruction=cleaned_instruction,
                elapsed_seconds=time.perf_counter() - t0,
            )
        except LlmError as exc:
            warn = (
                f"LLM Story Director ({provider.name}/{provider.model}) failed ({exc}); "
                "fell back cleanly to deterministic offline Story Director."
            )
            logger.warning(warn)
            final_plan = offline_plan.model_copy(
                update={"warnings": [*offline_plan.warnings, warn]}
            )

    save_editorial_plan(final_plan)
    logger.info(
        "Phase 6 editorial plan cached: %s (mode=%s, keep=%d, shorten=%d, remove=%d, review=%d)",
        editorial_plan_cache_path(media_cache_dir, profile.name),
        final_plan.director_mode,
        final_plan.kept_count,
        final_plan.shortened_count,
        final_plan.removed_count,
        final_plan.review_count,
    )
    return final_plan
