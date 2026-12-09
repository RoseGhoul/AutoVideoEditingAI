"""faster-whisper transcription engine with CUDA auto-probe and automatic CPU fallback."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from agents.transcript_analyst.vad import load_mono_float32_wav, run_silero_vad_samples
from core.config import TranscriptionConfig
from core.resource_manager import (
    ComputeSelection,
    register_nvidia_dll_directories,
    release_memory,
    select_whisper_compute,
)
from schemas.phase2 import (
    TrackTranscript,
    TranscriptSegment,
    TranscriptWord,
)

logger = logging.getLogger("ave.transcript.engine")


def role_to_speaker_label(track_role: str, track_index: int) -> str:
    """Map an audio track role to a deterministic speaker/source attribution label."""
    mapping = {
        "mic": "HOST",
        "discord_voice": "TEAMMATE",
        "game_audio": "GAME_AUDIO",
        "music": "MUSIC",
        "full_mix": "FULL_MIX",
    }
    return mapping.get((track_role or "").lower(), f"SPEAKER_A{track_index}")


class WhisperTranscriber:
    """Reusable faster-whisper model wrapper with explicit VRAM cleanup and CPU fallback."""

    def __init__(
        self,
        transcription_config: TranscriptionConfig,
        models_dir: Path,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        self.cfg = transcription_config
        self.models_dir = models_dir.resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model_size = model_size or transcription_config.model_size

        req_device = (device or transcription_config.device).lower()
        if req_device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"Unsupported device '{req_device}'. Use 'auto', 'cuda', or 'cpu'.")

        req_compute = compute_type or transcription_config.compute_type
        self.selection: ComputeSelection = select_whisper_compute(
            requested_device=req_device,  # type: ignore[arg-type]
            requested_compute_type=req_compute,
            min_cuda_free_vram_mb=transcription_config.min_cuda_free_vram_mb,
        )
        self.warnings: list[str] = list(self.selection.warnings)
        self._model: Any = None
        self.load_seconds: float = 0.0

    def _load_model(self, device: str, compute_type: str) -> Any:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        if device == "cuda":
            register_nvidia_dll_directories()
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        model = WhisperModel(
            self.model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=self.cfg.cpu_threads,
            download_root=str(self.models_dir),
        )
        self.load_seconds = round(time.perf_counter() - t0, 3)
        return model

    def ensure_loaded(self) -> Any:
        """Load the Whisper model lazily, automatically falling back to CPU on CUDA errors."""
        if self._model is not None:
            return self._model

        target_device = self.selection.resolved_device
        target_compute = self.selection.compute_type
        logger.info(
            "Loading faster-whisper model='%s' on device='%s' (compute_type='%s')...",
            self.model_size,
            target_device,
            target_compute,
        )
        try:
            self._model = self._load_model(target_device, target_compute)
            return self._model
        except Exception as exc:
            if target_device == "cuda":
                warn = (
                    f"CUDA initialization failed for faster-whisper ({exc}); "
                    "retrying automatically on CPU (int8)."
                )
                logger.warning(warn)
                self.warnings.append(warn)
                self.close()
                self.selection = self.selection.model_copy(
                    update={
                        "resolved_device": "cpu",
                        "compute_type": "int8",
                        "reason": f"Runtime CUDA fallback to CPU: {exc}",
                    }
                )
                self._model = self._load_model("cpu", "int8")
                return self._model
            raise

    def transcribe_track(
        self,
        wav_path: Path,
        audio_track_index: int,
        track_role: str = "unclassified",
        language: str | None = None,
    ) -> TrackTranscript:
        """Run Silero VAD + word-level faster-whisper transcription on a single WAV track."""
        resolved_wav = wav_path.resolve()
        speaker_label = role_to_speaker_label(track_role, audio_track_index)

        samples, sample_rate = load_mono_float32_wav(resolved_wav)
        if sample_rate != 16000:
            raise ValueError(
                f"Expected standardized 16000 Hz WAV from Phase 1, got {sample_rate} Hz: {resolved_wav}"
            )

        vad_summary = run_silero_vad_samples(
            samples=samples,
            sample_rate=sample_rate,
            audio_track_index=audio_track_index,
            threshold=self.cfg.vad_threshold,
            min_speech_duration_ms=self.cfg.vad_min_speech_duration_ms,
            min_silence_duration_ms=self.cfg.vad_min_silence_duration_ms,
            speech_pad_ms=self.cfg.vad_speech_pad_ms,
        )

        lang_setting = (language or self.cfg.language or "auto").strip()
        whisper_lang = None if lang_setting.lower() == "auto" else lang_setting

        model = self.ensure_loaded()

        t0 = time.perf_counter()
        try:
            segments_out, detected_lang, lang_prob = self._run_whisper(
                model=model,
                audio_samples=samples,
                audio_track_index=audio_track_index,
                track_role=track_role,
                speaker_label=speaker_label,
                whisper_lang=whisper_lang,
            )
        except RuntimeError as exc:
            if self.selection.resolved_device == "cuda":
                warn = (
                    f"CUDA inference failed on track A{audio_track_index} ({exc}); "
                    "falling back to CPU int8 and retrying track."
                )
                logger.warning(warn)
                self.warnings.append(warn)
                self.close()
                self.selection = self.selection.model_copy(
                    update={
                        "resolved_device": "cpu",
                        "compute_type": "int8",
                        "reason": f"Runtime CUDA inference fallback: {exc}",
                    }
                )
                model = self.ensure_loaded()
                t0 = time.perf_counter()
                segments_out, detected_lang, lang_prob = self._run_whisper(
                    model=model,
                    audio_samples=samples,
                    audio_track_index=audio_track_index,
                    track_role=track_role,
                    speaker_label=speaker_label,
                    whisper_lang=whisper_lang,
                )
            else:
                raise

        elapsed = round(time.perf_counter() - t0, 3)
        duration = vad_summary.total_duration_seconds
        rtf = round(elapsed / duration, 4) if duration > 0 else 0.0
        word_count = sum(
            len(seg.words) if seg.words else len(seg.text.split()) for seg in segments_out
        )

        return TrackTranscript(
            audio_track_index=audio_track_index,
            track_role=track_role,
            speaker_label=speaker_label,
            source_wav_path=str(resolved_wav),
            duration_seconds=duration,
            detected_language=detected_lang,
            language_probability=round(lang_prob, 4),
            vad=vad_summary,
            segments=segments_out,
            word_count=word_count,
            elapsed_seconds=elapsed,
            realtime_factor=rtf,
        )

    def _run_whisper(
        self,
        model: Any,
        audio_samples: np.ndarray,
        audio_track_index: int,
        track_role: str,
        speaker_label: str,
        whisper_lang: str | None,
    ) -> tuple[list[TranscriptSegment], str, float]:
        vad_params = {
            "threshold": self.cfg.vad_threshold,
            "min_speech_duration_ms": self.cfg.vad_min_speech_duration_ms,
            "min_silence_duration_ms": self.cfg.vad_min_silence_duration_ms,
            "speech_pad_ms": self.cfg.vad_speech_pad_ms,
        }
        raw_segments, info = model.transcribe(
            audio_samples,
            language=whisper_lang,
            beam_size=self.cfg.beam_size,
            word_timestamps=self.cfg.word_timestamps,
            vad_filter=self.cfg.vad_filter,
            vad_parameters=vad_params if self.cfg.vad_filter else None,
            condition_on_previous_text=self.cfg.condition_on_previous_text,
        )

        detected_lang = str(getattr(info, "language", "") or "")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

        parsed_segments: list[TranscriptSegment] = []
        for seg in raw_segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            words: list[TranscriptWord] = []
            for w in getattr(seg, "words", None) or []:
                w_text = (w.word or "").strip()
                if not w_text:
                    continue
                words.append(
                    TranscriptWord(
                        word=w_text,
                        start=round(max(0.0, float(w.start)), 4),
                        end=round(max(float(w.start), float(w.end)), 4),
                        probability=round(
                            max(0.0, min(1.0, float(getattr(w, "probability", 0.0) or 0.0))), 4
                        ),
                    )
                )
            parsed_segments.append(
                TranscriptSegment(
                    track_index=audio_track_index,
                    track_role=track_role,
                    speaker_label=speaker_label,
                    start=round(max(0.0, float(seg.start)), 4),
                    end=round(max(float(seg.start), float(seg.end)), 4),
                    text=text,
                    words=words,
                    avg_logprob=round(float(getattr(seg, "avg_logprob", 0.0) or 0.0), 4),
                    no_speech_prob=round(float(getattr(seg, "no_speech_prob", 0.0) or 0.0), 4),
                    compression_ratio=round(
                        float(getattr(seg, "compression_ratio", 0.0) or 0.0), 4
                    ),
                    language=detected_lang,
                )
            )
        return parsed_segments, detected_lang, lang_prob

    def close(self) -> None:
        """Explicitly release CTranslate2 model handles and reclaim memory/VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        release_memory()
