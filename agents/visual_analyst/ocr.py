"""Selective lightweight OCR engine using RapidOCR (ONNX Runtime CPU, zero GPU VRAM)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from schemas.phase4 import OcrDetection, VisualTimelinePoint

logger = logging.getLogger("ave.visual.ocr")


class SelectiveOcrEngine:
    """Lazy-loaded RapidOCR wrapper invoked only on HUD-changed or checkpoint frames."""

    def __init__(self, min_confidence: float = 0.55) -> None:
        self.min_confidence = min_confidence
        self._engine: Any = None
        self._failed: bool = False
        self.warning: str | None = None

    def _ensure_loaded(self) -> Any | None:
        if self._failed:
            return None
        if self._engine is not None:
            return self._engine
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR(
                det_use_cuda=False,
                cls_use_cuda=False,
                rec_use_cuda=False,
                use_angle_cls=False,
                intra_op_num_threads=4,
            )
            return self._engine
        except Exception as exc:
            self._failed = True
            self.warning = f"RapidOCR unavailable ({exc}); continuing without OCR."
            logger.warning(self.warning)
            return None

    def extract_from_frame(
        self,
        bgr_frame: np.ndarray,
        point: VisualTimelinePoint,
        roi_name: str = "full_frame",
    ) -> list[OcrDetection]:
        engine = self._ensure_loaded()
        if engine is None:
            return []
        try:
            raw_result, _ = engine(bgr_frame)
        except Exception as exc:
            logger.debug("RapidOCR frame error at t=%.2fs: %s", point.time_seconds, exc)
            return []

        if not raw_result:
            return []

        detections: list[OcrDetection] = []
        for item in raw_result:
            if not item or len(item) < 3:
                continue
            text = str(item[1] or "").strip()
            try:
                conf = float(item[2])
            except (TypeError, ValueError):
                conf = 0.0
            if not text or conf < self.min_confidence:
                continue
            detections.append(
                OcrDetection(
                    time_seconds=point.time_seconds,
                    frame_index=point.frame_index,
                    roi_name=roi_name,
                    text=text,
                    confidence=round(max(0.0, min(1.0, conf)), 4),
                )
            )
        return detections
