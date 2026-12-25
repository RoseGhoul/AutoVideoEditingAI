"""End-to-end Phase 8 Intelligent Subtitle Engine pipeline with Subtitle Verifier context and Resolve attachment."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from agents.subtitle_designer.exporters import (
    export_ass,
    export_fusion_textplus_template,
    export_per_track_srts,
    export_srt,
)
from agents.subtitle_designer.remapper import (
    build_subtitle_cues,
    remap_transcript_to_edm,
    verify_subtitle_sync,
)
from agents.subtitle_designer.styles import default_style_for_profile, get_subtitle_style
from agents.subtitle_verifier.pipeline import verify_transcript_pipeline
from agents.transcript_analyst.pipeline import transcribe_media
from agents.visual_analyst.pipeline import analyze_visual_intelligence
from core.config import AppConfig
from core.edit_planner import edm_cache_path, run_rough_cut_pipeline
from integrations.davinci.bridge import ResolveBridgeClient
from preprocessing.pipeline import ingest_media
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase4 import VisualIntelligenceManifest
from schemas.phase7 import EditDecisionManifest
from schemas.phase8 import (
    ResolveSubtitleImportResult,
    SubtitleManifest,
    VerifiedTranscriptReport,
)

logger = logging.getLogger("ave.subtitles.pipeline")


def subtitle_cache_path(media_cache_dir: Path, profile_name: str, style_name: str) -> Path:
    safe_p = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip().lower())
    safe_s = re.sub(r"[^a-zA-Z0-9_-]+", "_", style_name.strip().lower())
    return media_cache_dir / f"subtitles_{safe_p}_{safe_s}.json"


def _extract_ocr_prompt_terms(visual: VisualIntelligenceManifest | None, limit: int = 12) -> list[str]:
    if visual is None or not visual.ocr_detections:
        return []
    seen: set[str] = set()
    terms: list[str] = []
    for det in visual.ocr_detections:
        if det.confidence < 0.65:
            continue
        cleaned = re.sub(r"[^A-Za-z0-9\s'-]+", " ", det.text).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if 3 <= len(cleaned) <= 28 and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            terms.append(cleaned)
            if len(terms) >= limit:
                break
    return terms


def generate_subtitles(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    profile_name: str = "gameplay",
    style_name: str | None = None,
    whisper_model: str | None = None,
    task: str | None = None,
    language: str | None = None,
    force_transcribe: bool = False,
    verify_context: bool = True,
    verifier_provider: str | None = None,
    verifier_model: str | None = None,
    verified_report_override: VerifiedTranscriptReport | None = None,
    edm_override: EditDecisionManifest | None = None,
    target_duration_seconds: float | None = None,
    apply_to_resolve: bool = False,
    resolve_project_name: str | None = None,
    resolve_timeline_name: str | None = None,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> SubtitleManifest:
    """Remap verified English word-level transcript onto edited timeline, export SRT/ASS/Fusion template, and optionally import into Resolve."""
    t0 = time.perf_counter()
    eff_style_name = style_name or default_style_for_profile(profile_name)
    style = get_subtitle_style(eff_style_name)
    warnings: list[str] = []

    # 1. Obtain Phase 7 EDM (either passed directly or generated dry-run)
    edm = edm_override
    if edm is None:
        edm, _ = run_rough_cut_pipeline(
            source_path=source_path,
            config=config,
            project_root=project_root,
            profile_name=profile_name,
            target_duration_seconds=target_duration_seconds,
            dry_run=True,
            ocr_enabled=ocr_enabled,
            track_role_overrides=track_role_overrides,
        )

    # 2. Load cached Phase 1 manifest once (preserving track_role_overrides to avoid redundant re-extraction)
    manifest_p1 = ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )

    # 3. Load cached Phase 4 visual OCR (if available) to seed Whisper gaming prompt + Verifier glossary
    visual: VisualIntelligenceManifest | None = None
    try:
        visual = analyze_visual_intelligence(
            source_path=source_path,
            config=config,
            project_root=project_root,
            media_manifest=manifest_p1,
            ocr_enabled=ocr_enabled,
            force=False,
        )
    except Exception as exc:
        warnings.append(f"Visual OCR context unavailable ({exc}); continuing without OCR glossary.")

    ocr_terms = _extract_ocr_prompt_terms(visual)

    # 3. Obtain Phase 2 word-level English-translated transcript
    transcript = transcribe_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        model_size=whisper_model,
        task=task,
        language=language,
        extra_prompt_terms=ocr_terms,
        track_role_overrides=track_role_overrides,
        force=force_transcribe,
    )

    # 4. Optional Phase 3 audio intelligence for excitement/scream emphasis & genuine [laughs] detection
    audio_manifest: AudioIntelligenceManifest | None = None
    try:
        audio_manifest = analyze_audio_intelligence(
            source_path=source_path,
            config=config,
            project_root=project_root,
            track_role_overrides=track_role_overrides,
            force=False,
        )
    except Exception as exc:
        warnings.append(f"Audio emphasis unavailable ({exc}); using lexical emphasis heuristics only.")

    # 5. Run Subtitle Verifier Agent to repair gaming terms, translate residual slang, and inject [laughs]
    verified_report: VerifiedTranscriptReport | None = verified_report_override
    if verify_context and verified_report is None:
        verified_report = verify_transcript_pipeline(
            source_path=source_path,
            config=config,
            project_root=project_root,
            transcript_override=transcript,
            audio_override=audio_manifest,
            visual_override=visual,
            provider_override=verifier_provider,
            model_override=verifier_model,
            ocr_enabled=ocr_enabled,
            track_role_overrides=track_role_overrides,
            force=force or force_transcribe,
        )
        warnings.extend(verified_report.warnings)

    media_cache_dir = Path(edm.cache_dir) if edm.cache_dir else Path(transcript.cache_dir)
    cache_file = subtitle_cache_path(media_cache_dir, edm.profile_name, style.name)

    if not force and not force_transcribe and not apply_to_resolve and cache_file.is_file():
        try:
            cached = SubtitleManifest.model_validate_json(cache_file.read_text(encoding="utf-8"))
            if (
                cached.media_id == edm.media_id
                and cached.language_mode == "english"
                and cached.verified_context_used == (verified_report is not None)
                and abs(cached.edited_duration_seconds - edm.total_output_seconds) <= 0.1
                and cached.srt_path
                and Path(cached.srt_path).is_file()
            ):
                logger.info(
                    "Phase 8 subtitle cache hit for media_id=%s (profile=%s, style=%s)",
                    cached.media_id,
                    edm.profile_name,
                    style.name,
                )
                return cached.model_copy(update={"cache_hit": True})
        except Exception:
            pass

    # 6. Remap verified words + [laughs] cues post-cut -> segment naturally -> verify sync
    remapped_words, total_src_words, dropped_words = remap_transcript_to_edm(
        transcript=transcript,
        edm=edm,
        audio_manifest=audio_manifest,
        verified_report=verified_report,
    )
    cues = build_subtitle_cues(remapped_words=remapped_words, edm=edm, style=style)
    sync_val = verify_subtitle_sync(cues=cues, edm=edm, style=style)

    if not cues:
        warnings.append(
            "No spoken words overlapped the kept rough-cut clips (pure gameplay or silent voice track); "
            "generated empty SRT/ASS files cleanly."
        )

    # 7. Export SRT, styled ASS, and reusable Fusion Text+ template
    exports_dir = config.workspace.exports_dir(project_root)
    exports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_prof = re.sub(r"[^a-zA-Z0-9_-]+", "_", edm.profile_name)
    base = f"subtitles_{safe_prof}_{style.name}_{edm.media_id[:10]}_{stamp}"

    srt_path = export_srt(cues, exports_dir / f"{base}.srt")
    per_track_srts = export_per_track_srts(cues, exports_dir, base)
    ass_path = export_ass(cues, style, edm.width, edm.height, exports_dir / f"{base}.ass")
    fusion_tpl_path = export_fusion_textplus_template(
        style,
        project_root / "assets" / "fusion_templates" / f"ave_subtitle_{style.name}.setting",
    )

    # 8. Optional live DaVinci Resolve Studio import onto the edited rough-cut timeline
    resolve_result: ResolveSubtitleImportResult | None = None
    if apply_to_resolve:
        client = ResolveBridgeClient(config, project_root)
        resolve_result = client.attach_subtitles(
            srt_path=srt_path,
            fusion_template_path=fusion_tpl_path,
            expected_project_name=resolve_project_name,
            expected_timeline_name=resolve_timeline_name,
        )
        warnings.extend(resolve_result.warnings)

    hl_count = sum(len(c.highlighted_words) for c in cues)
    laughs_in_cues = sum(1 for c in cues if "[laughs]" in c.text.lower())
    manifest = SubtitleManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        media_id=edm.media_id,
        source_path=edm.source_path,
        profile_name=edm.profile_name,
        style_name=style.name,
        language_mode="english",
        verified_context_used=verified_report is not None,
        laughs_injected=laughs_in_cues,
        source_duration_seconds=edm.source_duration_seconds,
        edited_duration_seconds=edm.total_output_seconds,
        total_source_words=total_src_words,
        retained_words=len(remapped_words),
        dropped_cut_words=dropped_words,
        highlighted_word_count=hl_count,
        cues=cues,
        sync_validation=sync_val,
        srt_path=str(srt_path),
        per_track_srt_paths=per_track_srts,
        ass_path=str(ass_path),
        fusion_template_path=str(fusion_tpl_path),
        resolve_import=resolve_result,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        cache_dir=str(media_cache_dir),
        cache_hit=False,
        warnings=warnings,
    )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    _ = edm_cache_path(media_cache_dir, edm.profile_name)
    logger.info(
        "Phase 8 subtitles complete: cues=%d laughs=%d retained_words=%d/%d sync_valid=%s srt=%s",
        len(cues),
        laughs_in_cues,
        len(remapped_words),
        total_src_words,
        sync_val.is_valid,
        srt_path,
    )
    return manifest
