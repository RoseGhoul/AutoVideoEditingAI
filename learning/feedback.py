"""SQLite user feedback store, canonical highlight feature extraction, and AI-vs-User EDM timeline diffing."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from schemas.phase5 import CandidateHighlight, MultimodalFusionManifest
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase12 import (
    FeedbackAction,
    FeedbackRecord,
    FeedbackSource,
    FeedbackTargetType,
    TimelineDiffSummary,
)


def extract_candidate_features(candidate: CandidateHighlight) -> dict[str, float]:
    """Extract canonical 11-dimensional numeric feature vector from a Phase 5 CandidateHighlight."""
    b = candidate.breakdown
    return {
        "vocal_excitement": round(float(b.vocal_excitement), 4),
        "game_audio_intensity": round(float(b.game_audio_intensity), 4),
        "transcript_importance": round(float(b.transcript_importance), 4),
        "visual_activity": round(float(b.visual_activity), 4),
        "hud_ocr_significance": round(float(b.hud_ocr_significance), 4),
        "cross_modal_synergy": round(float(b.cross_modal_synergy), 4),
        "redundancy_penalty": round(float(b.redundancy_penalty), 4),
        "duration_norm": round(min(1.0, max(0.0, candidate.duration_seconds / 60.0)), 4),
        "modality_count_norm": round(min(1.0, len(candidate.modalities_present) / 3.0), 4),
        "do_not_fragment": 1.0 if candidate.do_not_fragment else 0.0,
        "base_score": round(float(candidate.score), 4),
    }


def extract_clip_fallback_features(clip: EditDecisionClip) -> dict[str, float]:
    """Synthesize a clean feature vector from an EditDecisionClip when Phase 5 breakdown is unavailable."""
    is_climax = clip.beat_role in ("climax", "payoff", "hook")
    has_speech = bool((clip.transcript_excerpt or "").strip())
    return {
        "vocal_excitement": round(clip.priority_score if is_climax else clip.priority_score * 0.7, 4),
        "game_audio_intensity": round(clip.priority_score * 0.65, 4),
        "transcript_importance": round(0.75 if has_speech else 0.2, 4),
        "visual_activity": round(clip.priority_score * 0.75, 4),
        "hud_ocr_significance": 0.3,
        "cross_modal_synergy": round(clip.confidence * 0.8, 4),
        "redundancy_penalty": 0.0,
        "duration_norm": round(min(1.0, max(0.0, clip.duration_seconds / 60.0)), 4),
        "modality_count_norm": 0.67 if has_speech else 0.33,
        "do_not_fragment": 1.0 if clip.do_not_fragment else 0.0,
        "base_score": round(float(clip.priority_score), 4),
    }


class FeedbackStore:
    """Lightweight local SQLite store persisting explicit and implicit user editing feedback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_events (
                    feedback_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    user_profile_id TEXT NOT NULL,
                    content_profile TEXT NOT NULL,
                    media_id TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    source TEXT NOT NULL,
                    numeric_value REAL,
                    text_value TEXT,
                    feature_vector_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    note TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_feedback_profile_target
                ON feedback_events (user_profile_id, target_type, created_at)
                """
            )

    def record(
        self,
        *,
        user_profile_id: str = "default",
        content_profile: str = "gameplay",
        media_id: str = "",
        target_type: FeedbackTargetType,
        target_id: str,
        action: FeedbackAction,
        source: FeedbackSource = "explicit_cli",
        numeric_value: float | None = None,
        text_value: str | None = None,
        feature_vector: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
        note: str = "",
        feedback_id: str | None = None,
        created_at: str | None = None,
    ) -> FeedbackRecord:
        rec = FeedbackRecord(
            feedback_id=feedback_id or f"FB_{uuid.uuid4().hex[:12]}",
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            user_profile_id=user_profile_id.strip() or "default",
            content_profile=content_profile.strip() or "gameplay",
            media_id=media_id,
            target_type=target_type,
            target_id=target_id,
            action=action,
            source=source,
            numeric_value=numeric_value,
            text_value=text_value,
            feature_vector=feature_vector or {},
            metadata=metadata or {},
            note=note,
        )
        self.record_many([rec])
        return rec

    def record_many(self, records: list[FeedbackRecord]) -> int:
        if not records:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO feedback_events (
                    feedback_id, created_at, user_profile_id, content_profile, media_id,
                    target_type, target_id, action, source, numeric_value, text_value,
                    feature_vector_json, metadata_json, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.feedback_id,
                        r.created_at,
                        r.user_profile_id,
                        r.content_profile,
                        r.media_id,
                        r.target_type,
                        r.target_id,
                        r.action,
                        r.source,
                        r.numeric_value,
                        r.text_value,
                        json.dumps(r.feature_vector, sort_keys=True),
                        json.dumps(r.metadata, sort_keys=True),
                        r.note,
                    )
                    for r in records
                ],
            )
        return len(records)

    def list_feedback(
        self,
        user_profile_id: str = "default",
        target_type: FeedbackTargetType | None = None,
        content_profile: str | None = None,
        limit: int | None = None,
    ) -> list[FeedbackRecord]:
        clauses = ["user_profile_id = ?"]
        params: list[Any] = [user_profile_id]
        if target_type is not None:
            clauses.append("target_type = ?")
            params.append(target_type)
        if content_profile is not None:
            clauses.append("content_profile = ?")
            params.append(content_profile)
        sql = f"SELECT * FROM feedback_events WHERE {' AND '.join(clauses)} ORDER BY created_at ASC, feedback_id ASC"
        if limit is not None and limit > 0:
            sql += f" LIMIT {int(limit)}"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[FeedbackRecord] = []
        for row in rows:
            out.append(
                FeedbackRecord(
                    feedback_id=row["feedback_id"],
                    created_at=row["created_at"],
                    user_profile_id=row["user_profile_id"],
                    content_profile=row["content_profile"],
                    media_id=row["media_id"],
                    target_type=row["target_type"],
                    target_id=row["target_id"],
                    action=row["action"],
                    source=row["source"],
                    numeric_value=row["numeric_value"],
                    text_value=row["text_value"],
                    feature_vector=json.loads(row["feature_vector_json"] or "{}"),
                    metadata=json.loads(row["metadata_json"] or "{}"),
                    note=row["note"] or "",
                )
            )
        return out

    def count_feedback(self, user_profile_id: str = "default") -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM feedback_events WHERE user_profile_id = ?",
                (user_profile_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def delete_profile_feedback(self, user_profile_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM feedback_events WHERE user_profile_id = ?",
                (user_profile_id,),
            )
        return int(cur.rowcount)


def _overlap_ratio(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
    denom = max(0.001, min(a_e - a_s, b_e - b_s))
    return inter / denom


def diff_edms_to_feedback(
    ai_edm: EditDecisionManifest,
    edited_edm: EditDecisionManifest,
    user_profile_id: str = "default",
    fusion_manifest: MultimodalFusionManifest | None = None,
    trim_threshold_seconds: float = 0.5,
) -> TimelineDiffSummary:
    """Compare an AI-generated EDM against a user-edited EDM to extract implicit preference feedback."""
    now_iso = datetime.now(timezone.utc).isoformat()
    cand_by_id: dict[str, CandidateHighlight] = {}
    if fusion_manifest is not None:
        cand_by_id = {c.candidate_id: c for c in fusion_manifest.candidates}

    edited_by_id = {c.clip_id: c for c in edited_edm.clips}
    used_edited_ids: set[str] = set()

    inferred: list[FeedbackRecord] = []
    approved = 0
    rejected = 0
    extended = 0
    shortened = 0
    deltas: list[float] = []

    for ai_clip in ai_edm.clips:
        match = edited_by_id.get(ai_clip.clip_id)
        if match is None:
            best_ov = 0.0
            for ed_clip in edited_edm.clips:
                if ed_clip.clip_id in used_edited_ids:
                    continue
                ov = _overlap_ratio(
                    ai_clip.source_start_seconds,
                    ai_clip.source_end_seconds,
                    ed_clip.source_start_seconds,
                    ed_clip.source_end_seconds,
                )
                if ov > best_ov and ov >= 0.45:
                    best_ov = ov
                    match = ed_clip

        cand = cand_by_id.get(ai_clip.source_ref_id)
        feats = extract_candidate_features(cand) if cand is not None else extract_clip_fallback_features(ai_clip)

        if match is None:
            rejected += 1
            inferred.append(
                FeedbackRecord(
                    feedback_id=f"DIFF_{ai_edm.media_id[:8]}_{ai_clip.clip_id}_rej",
                    created_at=now_iso,
                    user_profile_id=user_profile_id,
                    content_profile=ai_edm.profile_name,
                    media_id=ai_edm.media_id,
                    target_type="clip",
                    target_id=ai_clip.clip_id,
                    action="reject",
                    source="timeline_diff",
                    numeric_value=-round(ai_clip.duration_seconds, 3),
                    feature_vector=feats,
                    metadata={"source_ref_id": ai_clip.source_ref_id, "beat_role": ai_clip.beat_role},
                    note=f"Clip {ai_clip.clip_id} was removed in edited timeline.",
                )
            )
            continue

        used_edited_ids.add(match.clip_id)
        delta_s = round(match.duration_seconds - ai_clip.duration_seconds, 3)
        deltas.append(delta_s)

        if delta_s >= trim_threshold_seconds:
            extended += 1
            inferred.append(
                FeedbackRecord(
                    feedback_id=f"DIFF_{ai_edm.media_id[:8]}_{ai_clip.clip_id}_ext",
                    created_at=now_iso,
                    user_profile_id=user_profile_id,
                    content_profile=ai_edm.profile_name,
                    media_id=ai_edm.media_id,
                    target_type="clip",
                    target_id=ai_clip.clip_id,
                    action="trim_extend",
                    source="timeline_diff",
                    numeric_value=delta_s,
                    feature_vector=feats,
                    metadata={"source_ref_id": ai_clip.source_ref_id, "beat_role": ai_clip.beat_role},
                    note=f"Clip {ai_clip.clip_id} was extended by +{delta_s:.2f}s.",
                )
            )
        elif delta_s <= -trim_threshold_seconds:
            shortened += 1
            inferred.append(
                FeedbackRecord(
                    feedback_id=f"DIFF_{ai_edm.media_id[:8]}_{ai_clip.clip_id}_shrt",
                    created_at=now_iso,
                    user_profile_id=user_profile_id,
                    content_profile=ai_edm.profile_name,
                    media_id=ai_edm.media_id,
                    target_type="clip",
                    target_id=ai_clip.clip_id,
                    action="trim_shorten",
                    source="timeline_diff",
                    numeric_value=delta_s,
                    feature_vector=feats,
                    metadata={"source_ref_id": ai_clip.source_ref_id, "beat_role": ai_clip.beat_role},
                    note=f"Clip {ai_clip.clip_id} was shortened by {delta_s:.2f}s.",
                )
            )
        else:
            approved += 1
            inferred.append(
                FeedbackRecord(
                    feedback_id=f"DIFF_{ai_edm.media_id[:8]}_{ai_clip.clip_id}_app",
                    created_at=now_iso,
                    user_profile_id=user_profile_id,
                    content_profile=ai_edm.profile_name,
                    media_id=ai_edm.media_id,
                    target_type="clip",
                    target_id=ai_clip.clip_id,
                    action="approve",
                    source="timeline_diff",
                    numeric_value=delta_s,
                    feature_vector=feats,
                    metadata={"source_ref_id": ai_clip.source_ref_id, "beat_role": ai_clip.beat_role},
                    note=f"Clip {ai_clip.clip_id} kept untouched in edited timeline.",
                )
            )

    mean_delta = round(sum(deltas) / len(deltas), 3) if deltas else 0.0
    return TimelineDiffSummary(
        media_id=ai_edm.media_id,
        user_profile_id=user_profile_id,
        content_profile=ai_edm.profile_name,
        ai_clip_count=len(ai_edm.clips),
        edited_clip_count=len(edited_edm.clips),
        approved_untouched_count=approved,
        rejected_deleted_count=rejected,
        extended_clip_count=extended,
        shortened_clip_count=shortened,
        mean_duration_delta_seconds=mean_delta,
        inferred_records=inferred,
    )
