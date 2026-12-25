"""Pluggable visual and game-specific event detector architecture."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from core.config import VisualAnalysisConfig
from schemas.phase4 import OcrDetection, VisualEvent, VisualTimelinePoint


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def _group_boolean_runs(
    timeline: list[VisualTimelinePoint],
    predicate,
    step_seconds: float,
    max_gap_steps: int = 1,
) -> list[list[int]]:
    """Group indices where `predicate(point)` is True, bridging tiny single-step glitches."""
    hits = [i for i, pt in enumerate(timeline) if predicate(pt)]
    if not hits:
        return []
    runs: list[list[int]] = [[hits[0]]]
    for idx in hits[1:]:
        if idx - runs[-1][-1] <= max_gap_steps + 1:
            runs[-1].append(idx)
        else:
            runs.append([idx])
    return runs


class VisualDetectorPlugin(ABC):
    """Base interface for generic, tutorial, and game-specific visual event detectors."""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        timeline: list[VisualTimelinePoint],
        ocr_detections: list[OcrDetection],
        cfg: VisualAnalysisConfig,
    ) -> list[VisualEvent]:
        """Inspect sampled visual timeline and OCR hits to emit typed `VisualEvent`s."""


class GenericGameplayPlugin(VisualDetectorPlugin):
    """Detects scene cuts, action bursts, HUD changes, loading/static screens, and cutscenes."""

    name = "generic_gameplay"

    def detect(
        self,
        timeline: list[VisualTimelinePoint],
        ocr_detections: list[OcrDetection],
        cfg: VisualAnalysisConfig,
    ) -> list[VisualEvent]:
        if not timeline:
            return []
        step = 1.0 / max(cfg.sample_fps, 0.25)
        events: list[VisualEvent] = []

        # 1. Hard scene cuts
        for pt in timeline:
            if pt.is_scene_cut:
                events.append(
                    VisualEvent(
                        event_type="scene_cut",
                        start_seconds=pt.time_seconds,
                        end_seconds=round(pt.time_seconds + step, 4),
                        peak_seconds=pt.time_seconds,
                        confidence=_clamp01(0.60 + 0.40 * max(pt.hist_diff, pt.frame_diff)),
                        intensity=_clamp01(max(pt.hist_diff, pt.frame_diff)),
                        do_not_fragment=False,
                        plugin_name=self.name,
                        reason=f"Scene transition (hist_diff={pt.hist_diff:.2f}, frame_diff={pt.frame_diff:.2f}).",
                    )
                )

        # 2. Cinematic letterbox cutscenes (protected with do_not_fragment=True for immersion!)
        cutscene_runs = _group_boolean_runs(
            timeline, lambda p: p.is_letterboxed, step_seconds=step, max_gap_steps=1
        )
        for run in cutscene_runs:
            start_t = timeline[run[0]].time_seconds
            end_t = round(timeline[run[-1]].time_seconds + step, 4)
            if (end_t - start_t) >= 2.0:
                events.append(
                    VisualEvent(
                        event_type="cinematic_cutscene",
                        start_seconds=start_t,
                        end_seconds=end_t,
                        peak_seconds=round(0.5 * (start_t + end_t), 4),
                        confidence=0.85,
                        intensity=0.70,
                        do_not_fragment=True,
                        plugin_name=self.name,
                        reason="Letterboxed cinematic cutscene detected; protected against fragmentation.",
                    )
                )

        # 3. Loading screens (sustained dark or static screens) & idle menus
        static_runs = _group_boolean_runs(
            timeline,
            lambda p: (p.is_static or p.is_dark_frame) and not p.is_letterboxed,
            step_seconds=step,
            max_gap_steps=1,
        )
        for run in static_runs:
            start_t = timeline[run[0]].time_seconds
            end_t = round(timeline[run[-1]].time_seconds + step, 4)
            if (end_t - start_t) >= cfg.static_min_duration_seconds:
                dark_ratio = sum(1 for i in run if timeline[i].is_dark_frame) / len(run)
                ev_type = "loading_screen" if dark_ratio >= 0.4 else "static_or_menu"
                events.append(
                    VisualEvent(
                        event_type=ev_type,
                        start_seconds=start_t,
                        end_seconds=end_t,
                        peak_seconds=round(0.5 * (start_t + end_t), 4),
                        confidence=0.82 if ev_type == "loading_screen" else 0.72,
                        intensity=0.10,
                        do_not_fragment=False,
                        plugin_name=self.name,
                        reason=(
                            f"Sustained {'dark/loading' if ev_type == 'loading_screen' else 'static/menu'} "
                            f"screen ({end_t - start_t:.1f}s)."
                        ),
                    )
                )

        # 4. Visual action bursts (distinguish real combat/HUD turbulence from smooth map sprinting)
        action_runs = _group_boolean_runs(
            timeline,
            lambda p: p.motion_score >= cfg.action_motion_threshold
            or p.visual_activity >= max(0.55, cfg.action_motion_threshold + 0.08),
            step_seconds=step,
            max_gap_steps=1,
        )
        for run in action_runs:
            start_t = timeline[run[0]].time_seconds
            end_t = round(timeline[run[-1]].time_seconds + step, 4)
            if (end_t - start_t) >= max(1.0, step * 2):
                peak_idx = max(run, key=lambda i: timeline[i].visual_activity)
                peak_pt = timeline[peak_idx]
                max_hud = max(timeline[i].hud_change_score for i in run)
                # Protect true combat/intense arcs; leave smooth open-world sprinting trimmable
                is_combat_protected = (
                    max_hud >= cfg.hud_change_threshold * 1.15
                    or peak_pt.visual_activity >= 0.72
                )
                events.append(
                    VisualEvent(
                        event_type="visual_action_burst",
                        start_seconds=start_t,
                        end_seconds=end_t,
                        peak_seconds=peak_pt.time_seconds,
                        confidence=_clamp01(0.60 + 0.35 * peak_pt.visual_activity),
                        intensity=peak_pt.visual_activity,
                        do_not_fragment=is_combat_protected,
                        plugin_name=self.name,
                        reason=(
                            f"Sustained {'combat/HUD' if is_combat_protected else 'movement'} motion "
                            f"(peak_motion={peak_pt.motion_score:.2f}, activity={peak_pt.visual_activity:.2f}, "
                            f"max_hud={max_hud:.2f})."
                        ),
                    )
                )

        # 5. Significant HUD changes (outside full-screen scene cuts)
        hud_runs = _group_boolean_runs(
            timeline,
            lambda p: (not p.is_scene_cut) and p.hud_change_score >= cfg.hud_change_threshold,
            step_seconds=step,
            max_gap_steps=1,
        )
        for run in hud_runs:
            start_t = timeline[run[0]].time_seconds
            end_t = round(timeline[run[-1]].time_seconds + step, 4)
            peak_idx = max(run, key=lambda i: timeline[i].hud_change_score)
            peak_pt = timeline[peak_idx]
            top_roi = (
                max(peak_pt.hud_roi_scores.items(), key=lambda kv: kv[1])[0]
                if peak_pt.hud_roi_scores
                else ""
            )
            events.append(
                VisualEvent(
                    event_type="hud_change",
                    start_seconds=start_t,
                    end_seconds=end_t,
                    peak_seconds=peak_pt.time_seconds,
                    confidence=_clamp01(0.55 + 0.45 * min(1.0, peak_pt.hud_change_score * 3.0)),
                    intensity=_clamp01(peak_pt.hud_change_score * 3.0),
                    do_not_fragment=False,
                    plugin_name=self.name,
                    roi_name=top_roi,
                    reason=f"HUD region '{top_roi}' change spike ({peak_pt.hud_change_score:.2f}).",
                )
            )

        return events


class FpsHudPlugin(VisualDetectorPlugin):
    """Game-specific plugin for FPS/action HUD banners, killfeeds, and OCR gameplay keywords."""

    name = "fps_hud"

    _KEYWORDS = re.compile(
        r"\b(VICTORY|DEFEAT|DEFEATED|CLUTCH|ACE|ELIMINATED|KILL|HEADSHOT|BOSS|ROUND\s+WON|"
        r"MATCH\s+POINT|ACHIEVEMENT|LEVEL\s+UP|MISSION\s+COMPLETE|KNOCKED|REVIVE|RESCUE|WINNER|"
        r"NIGHTLORD|NIGHT\s+REIGN|DAY\s+[123]|NIGHT\s+[123]|GREAT\s+ENEMY|ENEMY\s+FELLED|"
        r"FELLED|DEMIGOD|LEGEND|SLAIN|YOU\s+DIED|TRICEPHALOS|GLADIUS|LIBRA|CALLIGO|ULTIMATE)\b",
        re.IGNORECASE,
    )

    def detect(
        self,
        timeline: list[VisualTimelinePoint],
        ocr_detections: list[OcrDetection],
        cfg: VisualAnalysisConfig,
    ) -> list[VisualEvent]:
        step = 1.0 / max(cfg.sample_fps, 0.25)
        events: list[VisualEvent] = []
        seen_buckets: set[tuple[int, str]] = set()

        for det in ocr_detections:
            match = self._KEYWORDS.search(det.text)
            if not match:
                continue
            kw = match.group(0).upper()
            bucket = (int(det.time_seconds // 3.0), kw)
            if bucket in seen_buckets:
                continue
            seen_buckets.add(bucket)
            events.append(
                VisualEvent(
                    event_type="ocr_keyword_hit",
                    start_seconds=det.time_seconds,
                    end_seconds=round(det.time_seconds + max(1.5, step * 2), 4),
                    peak_seconds=det.time_seconds,
                    confidence=det.confidence,
                    intensity=0.85,
                    do_not_fragment=True,
                    plugin_name=self.name,
                    roi_name=det.roi_name,
                    ocr_text=det.text,
                    reason=f"Gameplay HUD/banner keyword '{kw}' detected via OCR: '{det.text}'.",
                )
            )
        return events


class TutorialScreenPlugin(VisualDetectorPlugin):
    """Detects stable text-rich code/command/documentation screens and protects them from cuts."""

    name = "tutorial_screen"

    def detect(
        self,
        timeline: list[VisualTimelinePoint],
        ocr_detections: list[OcrDetection],
        cfg: VisualAnalysisConfig,
    ) -> list[VisualEvent]:
        if not ocr_detections:
            return []
        by_time: dict[float, list[OcrDetection]] = {}
        for det in ocr_detections:
            by_time.setdefault(det.time_seconds, []).append(det)

        tl_by_time = {pt.time_seconds: pt for pt in timeline}
        events: list[VisualEvent] = []
        for t_sec, dets in sorted(by_time.items()):
            total_chars = sum(len(d.text) for d in dets)
            pt = tl_by_time.get(t_sec)
            low_motion = (pt.motion_score < 0.20) if pt else True
            if len(dets) >= 3 and total_chars >= 25 and low_motion:
                avg_conf = sum(d.confidence for d in dets) / len(dets)
                sample_text = " | ".join(d.text for d in dets[:4])[:140]
                events.append(
                    VisualEvent(
                        event_type="tutorial_text_screen",
                        start_seconds=t_sec,
                        end_seconds=round(t_sec + max(3.0, cfg.ocr_checkpoint_interval_seconds * 0.5), 4),
                        peak_seconds=t_sec,
                        confidence=_clamp01(avg_conf),
                        intensity=0.65,
                        do_not_fragment=True,
                        plugin_name=self.name,
                        ocr_text=sample_text,
                        reason=f"Stable text-rich screen ({len(dets)} OCR blocks, {total_chars} chars); protected for tutorial clarity.",
                    )
                )
        return events


PLUGIN_REGISTRY: dict[str, type[VisualDetectorPlugin]] = {
    GenericGameplayPlugin.name: GenericGameplayPlugin,
    FpsHudPlugin.name: FpsHudPlugin,
    TutorialScreenPlugin.name: TutorialScreenPlugin,
}


def run_visual_plugins(
    plugin_names: list[str],
    timeline: list[VisualTimelinePoint],
    ocr_detections: list[OcrDetection],
    cfg: VisualAnalysisConfig,
) -> list[VisualEvent]:
    """Execute registered visual detector plugins and assign deterministic IDs (`VE0001`...)."""
    all_events: list[VisualEvent] = []
    for name in plugin_names:
        cls = PLUGIN_REGISTRY.get(name)
        if cls is None:
            raise ValueError(
                f"Unknown visual plugin '{name}'. Registered plugins: {sorted(PLUGIN_REGISTRY)}"
            )
        plugin = cls()
        all_events.extend(plugin.detect(timeline, ocr_detections, cfg))

    all_events.sort(key=lambda e: (e.start_seconds, -e.intensity))
    return [
        ev.model_copy(update={"event_id": f"VE{idx:04d}"})
        for idx, ev in enumerate(all_events, start=1)
    ]
