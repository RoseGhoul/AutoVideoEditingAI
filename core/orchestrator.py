"""Phase 13 Project Store, Checkpointed End-to-End Pipeline Orchestrator, Cancellation, Retry, and Override Engine."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agents.comedy_director.pipeline import run_creative_sfx_pipeline
from agents.creative_editor.pipeline import run_creative_edit_pipeline
from agents.creative_editor.presets import default_creative_preset_for_profile
from agents.quality_auditor.corrector import _rebuild_edm_output_coordinates
from agents.quality_auditor.pipeline import qa_cache_path, run_quality_audit_pipeline
from agents.story_director.pipeline import direct_story
from agents.subtitle_designer.pipeline import generate_subtitles
from core.config import AppConfig
from core.edit_planner import run_rough_cut_pipeline
from core.highlight_scorer import fusion_cache_path, run_multimodal_fusion
from core.resource_manager import release_gpu_memory
from core.timeline_mapper import build_audio_track_plan, frame_to_seconds, seconds_to_frame
from core.validator import validate_edit_manifest
from learning.feedback import extract_candidate_features, extract_clip_fallback_features
from learning.pipeline import record_explicit_feedback
from preprocessing.pipeline import ingest_media
from schemas.phase5 import MultimodalFusionManifest
from schemas.phase6 import EditorialPlanManifest
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase8 import SubtitleManifest
from schemas.phase9 import CreativePlacementManifest
from schemas.phase10 import CreativeEditManifest
from schemas.phase11 import QualityAuditManifest
from schemas.phase13 import (
    PIPELINE_STAGE_ORDER,
    ApplyOverrideRequest,
    ManualOverrideRecord,
    ProjectConfigSpec,
    ProjectJobState,
    ProjectRecord,
    ProjectResultsSummary,
    StageCheckpoint,
)

logger = logging.getLogger("ave.orchestrator")

_STAGE_LABELS: dict[str, str] = {
    "multimodal_fusion": "Phases 1–5: Multimodal Analysis & Highlight Fusion",
    "story_director": "Phase 6: AI Story Director",
    "rough_cut": "Phase 7: Automatic Rough-Cut EDM",
    "subtitles": "Phase 8: Verified English Subtitles",
    "memes_sfx": "Phase 9: Contextual Memes & SFX",
    "creative_polish": "Phase 10: Creative FX & Audio Mixing",
    "quality_audit": "Phase 11: Quality Assurance & Self-Correction",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_checkpoints() -> list[StageCheckpoint]:
    return [
        StageCheckpoint(stage_name=s, label=_STAGE_LABELS.get(s, s), status="pending")
        for s in PIPELINE_STAGE_ORDER
    ]


class ProjectStore:
    """Thread-safe local SQLite persistence for Studio projects, checkpoints, and overrides."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def create(self, name: str, config: ProjectConfigSpec) -> ProjectRecord:
        now = _now_iso()
        rec = ProjectRecord(
            project_id=f"PRJ_{uuid.uuid4().hex[:10]}",
            name=name.strip(),
            created_at=now,
            updated_at=now,
            config=config,
            job=ProjectJobState(checkpoints=default_checkpoints()),
        )
        return self.save(rec)

    def save(self, record: ProjectRecord) -> ProjectRecord:
        updated = record.model_copy(update={"updated_at": _now_iso()})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO projects (project_id, name, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    updated.project_id,
                    updated.name,
                    updated.created_at,
                    updated.updated_at,
                    updated.model_dump_json(),
                ),
            )
        return updated

    def get(self, project_id: str) -> ProjectRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return ProjectRecord.model_validate_json(row["payload_json"])

    def list_all(self) -> list[ProjectRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [ProjectRecord.model_validate_json(r["payload_json"]) for r in rows]

    def delete(self, project_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
        return cur.rowcount > 0


StageRunnerFn = Callable[[str, ProjectRecord, dict[str, Any], bool], tuple[str, str | None]]


class PipelineOrchestrator:
    """Manages background checkpointed pipeline runs with cancellation, retry, and recovery."""

    def __init__(
        self,
        project_root: Path,
        config: AppConfig,
        store: ProjectStore | None = None,
        stage_runner: StageRunnerFn | None = None,
    ) -> None:
        self.project_root = project_root
        self.config = config
        self.store = store or ProjectStore(project_root / "workspace" / "cache" / "projects.sqlite3")
        self._stage_runner = stage_runner
        self._lock = threading.RLock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}

    def is_running(self, project_id: str) -> bool:
        with self._lock:
            t = self._threads.get(project_id)
            return bool(t is not None and t.is_alive())

    def recover_stale_jobs(self) -> list[str]:
        """Recover any orphaned 'running'/'queued' jobs left behind by an unclean process exit."""
        recovered: list[str] = []
        for proj in self.store.list_all():
            if proj.job.status in ("running", "queued") and not self.is_running(proj.project_id):
                new_cps = [
                    cp.model_copy(
                        update={"status": "cancelled", "message": "Interrupted by unexpected restart; ready to resume."}
                    )
                    if cp.status == "running"
                    else cp
                    for cp in proj.job.checkpoints
                ]
                logs = proj.job.logs[-45:] + [
                    f"[{_now_iso()[:19]}] Startup crash recovery: marked orphaned job as cancelled (completed checkpoints preserved)."
                ]
                self.store.save(
                    proj.model_copy(
                        update={
                            "job": proj.job.model_copy(
                                update={
                                    "status": "cancelled",
                                    "current_stage": None,
                                    "finished_at": _now_iso(),
                                    "checkpoints": new_cps,
                                    "logs": logs,
                                }
                            )
                        }
                    )
                )
                recovered.append(proj.project_id)
        return recovered

    def start_job(
        self,
        project_id: str,
        *,
        resume_from_checkpoint: bool = True,
        force: bool = False,
        synchronous: bool = False,
    ) -> ProjectRecord:
        proj = self.store.get(project_id)
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")
        if self.is_running(project_id):
            raise RuntimeError(f"Project {project_id} already has an active running job.")

        job_id = f"JOB_{uuid.uuid4().hex[:8]}"
        existing_cps = {cp.stage_name: cp for cp in proj.job.checkpoints}
        new_cps: list[StageCheckpoint] = []
        for s in PIPELINE_STAGE_ORDER:
            prev = existing_cps.get(s)
            if resume_from_checkpoint and not force and prev is not None and prev.status == "completed":
                new_cps.append(prev)
            else:
                new_cps.append(StageCheckpoint(stage_name=s, label=_STAGE_LABELS.get(s, s), status="pending"))

        done_cnt = sum(1 for cp in new_cps if cp.status == "completed")
        init_pct = round((done_cnt / len(new_cps)) * 100.0, 1)
        log_msg = (
            f"[{_now_iso()[:19]}] Started {job_id} "
            f"(resume={resume_from_checkpoint}, force={force}, checkpoints_reused={done_cnt}/{len(new_cps)})"
        )
        job_state = ProjectJobState(
            job_id=job_id,
            status="running",
            progress_pct=init_pct,
            current_stage=None,
            started_at=_now_iso(),
            finished_at=None,
            error=None,
            logs=(proj.job.logs[-40:] + [log_msg]),
            checkpoints=new_cps,
        )
        proj = self.store.save(proj.model_copy(update={"job": job_state}))

        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[project_id] = cancel_ev

        if synchronous:
            self._execute_worker(project_id, cancel_ev, force=force)
            return self.store.get(project_id) or proj

        t = threading.Thread(
            target=self._execute_worker,
            args=(project_id, cancel_ev, force),
            name=f"ave-job-{project_id}",
            daemon=True,
        )
        with self._lock:
            self._threads[project_id] = t
        t.start()
        return proj

    def cancel_job(self, project_id: str) -> ProjectRecord:
        proj = self.store.get(project_id)
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")
        with self._lock:
            ev = self._cancel_events.get(project_id)
            if ev is not None:
                ev.set()
        if proj.job.status in ("running", "queued"):
            logs = proj.job.logs[-40:] + [f"[{_now_iso()[:19]}] Cancellation requested by user."]
            proj = self.store.save(
                proj.model_copy(
                    update={
                        "job": proj.job.model_copy(
                            update={"status": "cancelled", "finished_at": _now_iso(), "logs": logs}
                        )
                    }
                )
            )
        return proj

    def wait_for_job(self, project_id: str, timeout: float = 30.0) -> ProjectRecord | None:
        with self._lock:
            t = self._threads.get(project_id)
        if t is not None:
            t.join(timeout=timeout)
        return self.store.get(project_id)

    def _update_checkpoint(
        self,
        project_id: str,
        stage_name: str,
        *,
        status: str,
        message: str = "",
        elapsed: float = 0.0,
        artifact_path: str | None = None,
        results_patch: dict[str, Any] | None = None,
        log_line: str | None = None,
    ) -> ProjectRecord:
        proj = self.store.get(project_id)
        if proj is None:
            raise KeyError(project_id)
        now = _now_iso()
        cps: list[StageCheckpoint] = []
        for cp in proj.job.checkpoints:
            if cp.stage_name == stage_name:
                cps.append(
                    cp.model_copy(
                        update={
                            "status": status,
                            "started_at": cp.started_at or (now if status == "running" else None),
                            "finished_at": now if status in ("completed", "failed", "cancelled", "skipped") else None,
                            "elapsed_seconds": round(elapsed, 3) if elapsed > 0 else cp.elapsed_seconds,
                            "message": message or cp.message,
                            "artifact_path": artifact_path or cp.artifact_path,
                        }
                    )
                )
            else:
                cps.append(cp)

        done_cnt = sum(1 for c in cps if c.status in ("completed", "skipped"))
        pct = round((done_cnt / max(1, len(cps))) * 100.0, 1)
        logs = list(proj.job.logs[-45:])
        if log_line:
            logs.append(f"[{now[:19]}] {log_line}")

        new_results = (
            proj.results.model_copy(update=results_patch) if results_patch else proj.results
        )
        new_job = proj.job.model_copy(
            update={
                "current_stage": stage_name if status == "running" else proj.job.current_stage,
                "progress_pct": pct,
                "checkpoints": cps,
                "logs": logs,
            }
        )
        return self.store.save(proj.model_copy(update={"job": new_job, "results": new_results}))

    def _execute_worker(self, project_id: str, cancel_ev: threading.Event, force: bool) -> None:
        ctx: dict[str, Any] = {}
        try:
            proj = self.store.get(project_id)
            if proj is None:
                return
            for stage_name in PIPELINE_STAGE_ORDER:
                proj = self.store.get(project_id)
                if proj is None:
                    return
                if cancel_ev.is_set():
                    self._mark_final(project_id, "cancelled", error=None, note="Stopped cleanly at stage checkpoint.")
                    return

                cp = next((c for c in proj.job.checkpoints if c.stage_name == stage_name), None)
                if cp is not None and cp.status == "completed" and not force:
                    self._append_log(project_id, f"Reusing completed checkpoint for '{stage_name}'.")
                    continue

                self._update_checkpoint(
                    project_id,
                    stage_name,
                    status="running",
                    message=f"Running {_STAGE_LABELS.get(stage_name, stage_name)}...",
                    log_line=f"Starting stage '{stage_name}'",
                )
                t0 = time.perf_counter()
                if self._stage_runner is not None:
                    msg, art = self._stage_runner(stage_name, proj, ctx, force)
                    patch = ctx.pop("_results_patch", None)
                else:
                    msg, art, patch = self._run_builtin_stage(stage_name, proj, ctx, force=force)
                elapsed = time.perf_counter() - t0

                if cancel_ev.is_set():
                    self._update_checkpoint(
                        project_id,
                        stage_name,
                        status="cancelled",
                        message="Cancelled during stage execution.",
                        elapsed=elapsed,
                        log_line=f"Cancelled during stage '{stage_name}'",
                    )
                    self._mark_final(project_id, "cancelled", error=None, note="Cancelled by user.")
                    return

                self._update_checkpoint(
                    project_id,
                    stage_name,
                    status="completed",
                    message=msg,
                    elapsed=elapsed,
                    artifact_path=art,
                    results_patch=patch,
                    log_line=f"Completed '{stage_name}' in {elapsed:.2f}s — {msg}",
                )
                release_gpu_memory()

            self._mark_final(project_id, "completed", error=None, note="All pipeline stages completed successfully.")
        except Exception as exc:
            logger.exception("Orchestrator job failed for project %s", project_id)
            proj = self.store.get(project_id)
            cur_stage = proj.job.current_stage if proj else None
            if cur_stage:
                self._update_checkpoint(
                    project_id,
                    cur_stage,
                    status="failed",
                    message=str(exc),
                    log_line=f"Stage '{cur_stage}' FAILED: {exc}",
                )
            self._mark_final(project_id, "failed", error=str(exc), note=f"Job failed: {exc}")
        finally:
            with self._lock:
                self._cancel_events.pop(project_id, None)
                self._threads.pop(project_id, None)

    def _append_log(self, project_id: str, line: str) -> None:
        proj = self.store.get(project_id)
        if proj is None:
            return
        logs = proj.job.logs[-45:] + [f"[{_now_iso()[:19]}] {line}"]
        self.store.save(proj.model_copy(update={"job": proj.job.model_copy(update={"logs": logs})}))

    def _mark_final(self, project_id: str, status: str, error: str | None, note: str) -> None:
        proj = self.store.get(project_id)
        if proj is None:
            return
        logs = proj.job.logs[-45:] + [f"[{_now_iso()[:19]}] {note}"]
        pct = 100.0 if status == "completed" else proj.job.progress_pct
        self.store.save(
            proj.model_copy(
                update={
                    "job": proj.job.model_copy(
                        update={
                            "status": status,
                            "current_stage": None,
                            "progress_pct": pct,
                            "finished_at": _now_iso(),
                            "error": error,
                            "logs": logs,
                        }
                    )
                }
            )
        )

    def _run_builtin_stage(
        self,
        stage_name: str,
        proj: ProjectRecord,
        ctx: dict[str, Any],
        *,
        force: bool,
    ) -> tuple[str, str | None, dict[str, Any]]:
        cfg = proj.config
        video_path = Path(cfg.source_video_path)
        if not video_path.is_absolute():
            video_path = (self.project_root / video_path).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Source video not found: {video_path}")

        overrides = cfg.track_role_overrides or None
        ocr_arg = False if not cfg.ocr_enabled else None
        preset_eff = cfg.creative_preset or default_creative_preset_for_profile(cfg.profile_name)

        if stage_name == "multimodal_fusion":
            fusion = run_multimodal_fusion(
                source_path=video_path,
                config=self.config,
                project_root=self.project_root,
                profile_name=cfg.profile_name,
                ocr_enabled=ocr_arg,
                track_role_overrides=overrides,
                force=force,
                personal_profile_id=cfg.personal_profile_id or None,
            )
            ctx["fusion"] = fusion
            art = str(fusion_cache_path(Path(fusion.cache_dir), cfg.profile_name))
            return (
                f"{len(fusion.candidates)} highlights, {len(fusion.trim_candidates)} trim zones",
                art,
                {
                    "media_id": fusion.media_id,
                    "source_duration_seconds": fusion.duration_seconds,
                    "candidate_count": len(fusion.candidates),
                    "cache_dir": fusion.cache_dir,
                },
            )

        if stage_name == "story_director":
            if cfg.keep_full_video:
                summary = "Keep Full Video mode active — preserving 100% of raw recording without cuts or shortening."
                return (
                    "Full video preserved (no cuts)",
                    None,
                    {"narrative_summary": summary},
                )
            plan = direct_story(
                source_path=video_path,
                config=self.config,
                project_root=self.project_root,
                profile_name=cfg.profile_name,
                target_duration_seconds=cfg.target_duration_seconds,
                user_instruction=cfg.user_instruction,
                provider_override=cfg.director_provider,
                ocr_enabled=ocr_arg,
                track_role_overrides=overrides,
                force=force or bool(cfg.user_instruction.strip()),
            )
            ctx["plan"] = plan
            art = str(Path(plan.cache_dir) / f"editorial_plan_{plan.profile_name}.json")
            return (
                f"keep={plan.kept_count}, shorten={plan.shortened_count}, remove={plan.removed_count}",
                art,
                {"narrative_summary": plan.narrative_summary, "cache_dir": plan.cache_dir},
            )

        if stage_name == "rough_cut":
            if cfg.keep_full_video:
                media = ingest_media(
                    source_path=video_path,
                    config=self.config,
                    project_root=self.project_root,
                    track_role_overrides=overrides,
                    force=False,
                )
                vs = media.video_stream
                fps_n = vs.fps_num or 30
                fps_d = vs.fps_den or 1
                total_frames = max(1, seconds_to_frame(media.duration_seconds, fps_n, fps_d))
                total_sec = round(frame_to_seconds(total_frames, fps_n, fps_d), 4)
                full_clip = EditDecisionClip(
                    clip_id="C0001",
                    order_index=1,
                    source_decision_id="FULL_VIDEO",
                    source_ref_id="FULL_0001",
                    beat_role="action",
                    source_start_frame=0,
                    source_end_frame=total_frames,
                    source_start_seconds=0.0,
                    source_end_seconds=total_sec,
                    output_start_frame=0,
                    output_end_frame=total_frames,
                    output_start_seconds=0.0,
                    output_end_seconds=total_sec,
                    confidence=1.0,
                    priority_score=1.0,
                    do_not_fragment=True,
                    reason="Keep Full Video mode: 100% uncut source timeline.",
                )
                edm = EditDecisionManifest(
                    created_at=_now_iso(),
                    media_id=media.media_id,
                    source_path=media.source_path,
                    working_video_path=media.working_video_path,
                    fps_num=fps_n,
                    fps_den=fps_d,
                    nominal_fps=round(fps_n / fps_d, 4),
                    width=vs.width,
                    height=vs.height,
                    total_source_frames=total_frames,
                    source_duration_seconds=media.duration_seconds,
                    source_start_timecode=vs.start_timecode or "00:00:00:00",
                    profile_name=cfg.profile_name,
                    pacing_style="immersive",
                    director_mode="keep_full_video",
                    narrative_summary="Keep Full Video mode: 100% uncut recording with subtitles, SFX, and polish.",
                    audio_tracks=build_audio_track_plan(media),
                    clips=[full_clip],
                    total_output_frames=total_frames,
                    total_output_seconds=total_sec,
                    compression_ratio=1.0,
                    cache_dir=media.cache_dir,
                )
                val = validate_edit_manifest(edm)
                edm = edm.model_copy(update={"validation": val})
                exports_dir = self.config.workspace.exports_dir(self.project_root)
                exports_dir.mkdir(parents=True, exist_ok=True)
                edm_out = exports_dir / f"full_uncut_edm_{cfg.profile_name}_{media.media_id[:10]}.json"
                edm_out.write_text(edm.model_dump_json(indent=2), encoding="utf-8")
                ctx["edm"] = edm
                return (
                    f"1 full uncut clip ({edm.total_output_seconds:.1f}s / 100% kept), valid={val.is_valid}",
                    str(edm_out),
                    {
                        "media_id": edm.media_id,
                        "source_duration_seconds": edm.source_duration_seconds,
                        "edited_duration_seconds": edm.total_output_seconds,
                        "clip_count": 1,
                        "edm_path": str(edm_out),
                        "corrected_edm_path": None,
                        "cache_dir": edm.cache_dir,
                    },
                )

            edm, report = run_rough_cut_pipeline(
                source_path=video_path,
                config=self.config,
                project_root=self.project_root,
                profile_name=cfg.profile_name,
                target_duration_seconds=cfg.target_duration_seconds,
                user_instruction=cfg.user_instruction,
                provider_override=cfg.director_provider,
                dry_run=True,
                ocr_enabled=ocr_arg,
                track_role_overrides=overrides,
                force_direct=False,
            )
            ctx["edm"] = edm
            return (
                f"{len(edm.clips)} clips ({edm.total_output_seconds:.1f}s), valid={report.validation.is_valid}",
                report.edm_path,
                {
                    "media_id": edm.media_id,
                    "source_duration_seconds": edm.source_duration_seconds,
                    "edited_duration_seconds": edm.total_output_seconds,
                    "clip_count": len(edm.clips),
                    "edm_path": report.edm_path,
                    "cache_dir": edm.cache_dir,
                },
            )

        if stage_name == "subtitles":
            sub = generate_subtitles(
                source_path=video_path,
                config=self.config,
                project_root=self.project_root,
                profile_name=cfg.profile_name,
                style_name=cfg.subtitle_style,
                target_duration_seconds=cfg.target_duration_seconds,
                edm_override=ctx.get("edm"),
                ocr_enabled=ocr_arg,
                track_role_overrides=overrides,
                force_transcribe=force,
                force=force,
            )
            ctx["subtitles"] = sub
            per_track_msg = f", {len(sub.per_track_srt_paths)} separate track SRTs" if sub.per_track_srt_paths else ""
            return (
                f"{len(sub.cues)} cues ({sub.style_name}, sync={sub.sync_validation.is_valid}{per_track_msg})",
                sub.srt_path,
                {
                    "subtitle_cue_count": len(sub.cues),
                    "srt_path": sub.srt_path,
                    "per_track_srt_paths": sub.per_track_srt_paths,
                },
            )

        if stage_name == "memes_sfx":
            sfx = run_creative_sfx_pipeline(
                source_path=video_path,
                config=self.config,
                project_root=self.project_root,
                profile_name=cfg.profile_name,
                target_duration_seconds=cfg.target_duration_seconds,
                edm_override=ctx.get("edm"),
                ocr_enabled=ocr_arg,
                track_role_overrides=overrides,
                force=force,
            )
            ctx["sfx"] = sfx
            return (
                f"{sfx.placed_sfx_count} SFX placed ({sfx.effective_sfx_per_minute:.1f}/min)",
                str(Path(sfx.cache_dir) / f"creative_sfx_{cfg.profile_name}.json"),
                {"sfx_placed_count": sfx.placed_sfx_count},
            )

        if stage_name == "creative_polish":
            cr = run_creative_edit_pipeline(
                source_path=video_path,
                config=self.config,
                project_root=self.project_root,
                profile_name=cfg.profile_name,
                preset_name=preset_eff,
                intensity_override=cfg.effect_intensity,
                target_duration_seconds=cfg.target_duration_seconds,
                edm_override=ctx.get("edm"),
                subtitle_manifest_override=ctx.get("subtitles"),
                sfx_manifest_override=ctx.get("sfx"),
                ocr_enabled=ocr_arg,
                track_role_overrides=overrides,
                force=force,
            )
            ctx["creative"] = cr
            return (
                f"{len(cr.visual_effects)} VFX, {len(cr.audio_mix.duck_windows)} duck windows ({cr.preset_name})",
                str(Path(cr.cache_dir) / f"creative_edit_{cfg.profile_name}_{cr.preset_name}.json"),
                {"visual_fx_count": len(cr.visual_effects)},
            )

        if stage_name == "quality_audit":
            qa = run_quality_audit_pipeline(
                source_path=video_path,
                config=self.config,
                project_root=self.project_root,
                profile_name=cfg.profile_name,
                preset_name=preset_eff,
                target_duration_seconds=cfg.target_duration_seconds,
                auto_fix=cfg.auto_fix_qa,
                max_iterations=cfg.max_qa_iterations,
                edm_override=ctx.get("edm"),
                ocr_enabled=ocr_arg,
                track_role_overrides=overrides,
                force=force,
            )
            ctx["qa"] = qa
            return (
                f"QA {'PASS' if qa.passed else 'REVIEW'} ({qa.initial_quality_score:.0f}->{qa.final_quality_score:.0f}, fixes={len(qa.corrective_actions)})",
                qa.audit_report_md_path,
                {
                    "qa_initial_score": qa.initial_quality_score,
                    "qa_final_score": qa.final_quality_score,
                    "qa_passed": qa.passed,
                    "qa_fixes_applied": len(qa.corrective_actions),
                    "human_review_count": len(qa.human_review_items),
                    "corrected_edm_path": qa.corrected_edm_path,
                    "audit_report_md_path": qa.audit_report_md_path,
                },
            )

        raise ValueError(f"Unknown pipeline stage: {stage_name}")


def load_project_artifacts(proj: ProjectRecord) -> dict[str, Any]:
    """Load cached Phase 5–11 JSON artifacts for a project so the UI can inspect highlights, clips, SFX, and QA."""
    out: dict[str, Any] = {
        "fusion": None,
        "editorial_plan": None,
        "edm": None,
        "subtitles": None,
        "sfx": None,
        "creative": None,
        "qa": None,
    }
    cache_dir = Path(proj.results.cache_dir) if proj.results.cache_dir else None
    prof = proj.config.profile_name
    preset = proj.config.creative_preset or default_creative_preset_for_profile(prof)

    def _read_model(path: Path | None, cls: Any) -> Any:
        if path is None or not path.is_file():
            return None
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    # Prefer corrected EDM over raw EDM if present
    edm_file = (
        Path(proj.results.corrected_edm_path)
        if proj.results.corrected_edm_path and Path(proj.results.corrected_edm_path).is_file()
        else (Path(proj.results.edm_path) if proj.results.edm_path else None)
    )
    out["edm"] = _read_model(edm_file, EditDecisionManifest)

    if cache_dir and cache_dir.is_dir():
        out["fusion"] = _read_model(fusion_cache_path(cache_dir, prof), MultimodalFusionManifest)
        out["editorial_plan"] = _read_model(cache_dir / f"editorial_plan_{prof}.json", EditorialPlanManifest)
        out["sfx"] = _read_model(cache_dir / f"creative_sfx_{prof}.json", CreativePlacementManifest)
        out["creative"] = _read_model(cache_dir / f"creative_edit_{prof}_{preset}.json", CreativeEditManifest)
        out["qa"] = _read_model(qa_cache_path(cache_dir, prof, preset), QualityAuditManifest)
        sub_files = sorted(cache_dir.glob(f"subtitles_{prof}_*.json"))
        if sub_files:
            out["subtitles"] = _read_model(sub_files[-1], SubtitleManifest)
    return out


def apply_manual_override(
    project_root: Path,
    store: ProjectStore,
    project_id: str,
    req: ApplyOverrideRequest,
) -> tuple[ProjectRecord, ManualOverrideRecord]:
    """Apply a user manual override to a project's EDM/review state and feed Phase 12 Personalization."""
    proj = store.get(project_id)
    if proj is None:
        raise KeyError(f"Project not found: {project_id}")

    ov = ManualOverrideRecord(
        override_id=f"OV_{uuid.uuid4().hex[:8]}",
        created_at=_now_iso(),
        target_type=req.target_type,
        target_id=req.target_id,
        action=req.action,
        delta_seconds=req.delta_seconds,
        note=req.note,
    )

    artifacts = load_project_artifacts(proj)
    edm: EditDecisionManifest | None = artifacts.get("edm")
    fusion: MultimodalFusionManifest | None = artifacts.get("fusion")
    cand_by_id = {c.candidate_id: c for c in fusion.candidates} if fusion else {}

    new_results = proj.results
    feature_vec: dict[str, float] = {}
    fb_action: str = "approve"
    fb_target_type: str = "clip"
    fb_num: float | None = req.delta_seconds if req.delta_seconds else None

    if req.target_type == "clip" and edm is not None:
        clips = list(edm.clips)
        target_clip = next((c for c in clips if c.clip_id == req.target_id), None)
        if target_clip is not None:
            cand = cand_by_id.get(target_clip.source_ref_id)
            feature_vec = (
                extract_candidate_features(cand)
                if cand is not None
                else extract_clip_fallback_features(target_clip)
            )
            edm_mutated = False
            if req.action == "reject" and len(clips) > 1:
                clips = [c for c in clips if c.clip_id != req.target_id]
                edm_mutated = True
                fb_action = "reject"
            elif req.action == "extend":
                delta = req.delta_seconds if req.delta_seconds > 0 else 2.0
                add_f = seconds_to_frame(delta, edm.fps_num, edm.fps_den)
                new_end = min(edm.total_source_frames, target_clip.source_end_frame + max(1, add_f))
                clips = [
                    c.model_copy(update={"source_end_frame": new_end}) if c.clip_id == req.target_id else c
                    for c in clips
                ]
                edm_mutated = True
                fb_action = "trim_extend"
                fb_num = delta
            elif req.action == "shorten":
                delta = abs(req.delta_seconds) if req.delta_seconds else 2.0
                sub_f = seconds_to_frame(delta, edm.fps_num, edm.fps_den)
                new_end = max(target_clip.source_start_frame + 15, target_clip.source_end_frame - max(1, sub_f))
                clips = [
                    c.model_copy(update={"source_end_frame": new_end}) if c.clip_id == req.target_id else c
                    for c in clips
                ]
                edm_mutated = True
                fb_action = "trim_shorten"
                fb_num = -delta
            else:
                fb_action = "approve"

            if edm_mutated:
                updated_edm = _rebuild_edm_output_coordinates(edm, clips)
                out_dir = project_root / "workspace" / "exports"
                out_dir.mkdir(parents=True, exist_ok=True)
                ov_edm_path = out_dir / f"ui_overridden_edm_{proj.project_id}.json"
                ov_edm_path.write_text(updated_edm.model_dump_json(indent=2), encoding="utf-8")
                new_results = new_results.model_copy(
                    update={
                        "corrected_edm_path": str(ov_edm_path),
                        "clip_count": len(updated_edm.clips),
                        "edited_duration_seconds": updated_edm.total_output_seconds,
                    }
                )
    elif req.target_type == "highlight":
        fb_target_type = "highlight"
        cand = cand_by_id.get(req.target_id)
        if cand is not None:
            feature_vec = extract_candidate_features(cand)
        fb_action = "reject" if req.action == "reject" else "approve"
    elif req.target_type == "sfx":
        fb_target_type = "sfx"
        fb_action = "dislike" if req.action in ("reject", "block_sfx") else "prefer"
    elif req.target_type == "human_review":
        fb_target_type = "human_review"
        fb_action = "reject" if req.action == "reject" else "approve"

    if req.record_personalization:
        record_explicit_feedback(
            project_root=project_root,
            user_profile_id=proj.config.personal_profile_id or "default",
            content_profile=proj.config.profile_name,
            media_id=proj.results.media_id,
            target_type=fb_target_type,  # type: ignore[arg-type]
            target_id=req.target_id,
            action=fb_action,  # type: ignore[arg-type]
            numeric_value=fb_num,
            feature_vector=feature_vec,
            note=req.note or f"UI override: {req.action}",
            source="ui_override",
            auto_retrain=True,
        )

    updated_proj = store.save(
        proj.model_copy(
            update={
                "results": new_results,
                "overrides": proj.overrides + [ov],
            }
        )
    )
    return updated_proj, ov
