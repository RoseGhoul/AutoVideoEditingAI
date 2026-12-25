"""faster-whisper transcription engine with CUDA auto-probe and automatic CPU fallback."""

from __future__ import annotations

import logging
import os
import re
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
    TranscriptPassResult,
    TranscriptSegment,
    TranscriptWord,
)

logger = logging.getLogger("ave.transcript.engine")

_SILENCE_HALLUCINATION_RE = re.compile(
    r"^(thank you( very much| for watching| so much)?|thanks for watching|"
    r"please subscribe|subscribe|like and subscribe|you|bye\.?|mbc news|"
    r"subtitles by .*|amara\.org)[.!?\s]*$",
    re.IGNORECASE,
)

_PROMPT_LEAK_RE = re.compile(
    r"(gaming commentary in (english|hindi)|translated to (natural|non-)?english|"
    r"context terms:|use accurate gaming terminology)",
    re.IGNORECASE,
)


def _normalize_audio_for_whisper(samples: np.ndarray) -> np.ndarray:
    """Peak-normalize quiet microphone/Discord tracks before Whisper so low-level speech isn't dropped."""
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4 or peak >= 0.70:
        return samples
    # Cap gain at 12x (~+21.6 dB) so near-silent noise floors are never over-amplified
    gain = min(12.0, 0.85 / peak)
    if gain <= 1.15:
        return samples
    return np.clip(samples * gain, -1.0, 1.0).astype(np.float32)


def _is_whisper_silence_hallucination(text: str, duration_s: float, no_speech_prob: float) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if _PROMPT_LEAK_RE.search(cleaned):
        return True
    if _SILENCE_HALLUCINATION_RE.match(cleaned) and (duration_s < 0.75 or no_speech_prob > 0.45):
        return True
    return False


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

        # Avoid duplicating 1.5GB+ models if already cached in default HuggingFace hub cache
        local_model_dir = self.models_dir / f"models--Systran--faster-whisper-{self.model_size}"
        default_hf_dir = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / f"models--Systran--faster-whisper-{self.model_size}"
        )
        download_root = (
            None
            if (default_hf_dir.is_dir() and not local_model_dir.is_dir())
            else str(self.models_dir)
        )

        t0 = time.perf_counter()
        model = WhisperModel(
            self.model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=self.cfg.cpu_threads,
            download_root=download_root,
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
        task: str | None = None,
        extra_prompt_terms: list[str] | None = None,
        custom_prompt: str | None = None,
        extraction_passes: int | None = None,
    ) -> TrackTranscript:
        """Run Silero VAD + 1- or 3-pass word-level faster-whisper extraction on a single WAV track."""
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
        eff_task = (task or self.cfg.task or "translate").strip().lower()
        whisper_lang = None if lang_setting.lower() in ("auto", "hinglish") else lang_setting
        num_passes = extraction_passes if extraction_passes is not None else self.cfg.extraction_passes
        num_passes = max(1, min(3, int(num_passes)))

        # Build the 1- or 3-pass decoding schedule (reusing the same loaded GPU model & VAD!):
        # Pass 1: auto-detect translate (beam=5, temp=0.0) -> strong on mixed English + gaming terms
        # Pass 2: explicit Hindi->English translate (beam=3, temp=0.0) -> catches Hindi/Hinglish clauses Pass 1 misses
        # Pass 3: English verbatim (beam=3, temp=0.2) -> anchors exact English gaming callouts & catches hallucinations
        pass_specs: list[tuple[str, str, str | None, int, float]] = [
            ("auto_translate" if eff_task == "translate" else "primary_transcribe", eff_task, whisper_lang, self.cfg.beam_size, 0.0),
        ]
        if num_passes >= 2:
            pass_specs.append(("hindi_translate", "translate", "hi", max(3, self.cfg.beam_size - 2), 0.0))
        if num_passes >= 3:
            pass_specs.append(("en_gaming_verbatim", "transcribe", "en", max(3, self.cfg.beam_size - 2), 0.2))

        model = self.ensure_loaded()

        t0_all = time.perf_counter()
        pass_results: list[TranscriptPassResult] = []
        primary_segments: list[TranscriptSegment] = []
        detected_lang = ""
        lang_prob = 0.0

        for p_idx, (p_name, p_task, p_lang, p_beam, p_temp) in enumerate(pass_specs, start=1):
            logger.info(
                "Whisper pass %d/%d [%s] on A%d (task=%s, lang=%s, beam=%d, temp=%.1f)...",
                p_idx,
                len(pass_specs),
                p_name,
                audio_track_index,
                p_task,
                p_lang or "auto",
                p_beam,
                p_temp,
            )
            tp0 = time.perf_counter()
            try:
                segs, d_lang, l_prob = self._run_whisper(
                    model=model,
                    audio_samples=samples,
                    audio_track_index=audio_track_index,
                    track_role=track_role,
                    speaker_label=speaker_label,
                    whisper_lang=p_lang,
                    task=p_task,
                    extra_prompt_terms=extra_prompt_terms,
                    custom_prompt=custom_prompt,
                    beam_size=p_beam,
                    temperature=p_temp,
                )
            except RuntimeError as exc:
                if self.selection.resolved_device == "cuda":
                    warn = (
                        f"CUDA inference failed on track A{audio_track_index} ({exc}); "
                        "falling back to CPU int8 and retrying pass."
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
                    tp0 = time.perf_counter()
                    segs, d_lang, l_prob = self._run_whisper(
                        model=model,
                        audio_samples=samples,
                        audio_track_index=audio_track_index,
                        track_role=track_role,
                        speaker_label=speaker_label,
                        whisper_lang=p_lang,
                        task=p_task,
                        extra_prompt_terms=extra_prompt_terms,
                        custom_prompt=custom_prompt,
                        beam_size=p_beam,
                        temperature=p_temp,
                    )
                else:
                    raise

            p_elapsed = round(time.perf_counter() - tp0, 3)
            p_words = sum(len(s.words) if s.words else len(s.text.split()) for s in segs)
            pass_results.append(
                TranscriptPassResult(
                    pass_index=p_idx,
                    pass_name=p_name,
                    task=p_task,
                    language=p_lang or "auto",
                    beam_size=p_beam,
                    temperature=p_temp,
                    detected_language=d_lang,
                    language_probability=round(l_prob, 4),
                    segments=segs,
                    word_count=p_words,
                    elapsed_seconds=p_elapsed,
                )
            )
            if p_idx == 1:
                primary_segments = segs
                detected_lang = d_lang
                lang_prob = l_prob

        elapsed = round(time.perf_counter() - t0_all, 3)
        duration = vad_summary.total_duration_seconds
        rtf = round(elapsed / duration, 4) if duration > 0 else 0.0
        word_count = sum(
            len(seg.words) if seg.words else len(seg.text.split()) for seg in primary_segments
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
            segments=primary_segments,
            extraction_passes=pass_results,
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
        task: str = "translate",
        extra_prompt_terms: list[str] | None = None,
        custom_prompt: str | None = None,
        beam_size: int | None = None,
        temperature: float = 0.0,
    ) -> tuple[list[TranscriptSegment], str, float]:
        norm_samples = _normalize_audio_for_whisper(audio_samples)
        vad_params = {
            "threshold": self.cfg.vad_threshold,
            "min_speech_duration_ms": self.cfg.vad_min_speech_duration_ms,
            "min_silence_duration_ms": self.cfg.vad_min_silence_duration_ms,
            "speech_pad_ms": self.cfg.vad_speech_pad_ms,
        }
        # Never inject meta-instruction sentences into Whisper's `translate` decoder:
        # Whisper treats `initial_prompt` as a transcript prefix and echoes it on quiet/Hindi audio.
        # Keep translate passes prompt-free; on English verbatim pass, supply only compact glossary terms.
        prompt = ""
        if task != "translate":
            if extra_prompt_terms:
                dedup_terms = [t.strip() for t in extra_prompt_terms if t.strip()][:12]
                if dedup_terms:
                    prompt = ", ".join(dedup_terms)

        transcribe_kwargs: dict[str, Any] = {
            "task": task,
            "language": whisper_lang,
            "beam_size": beam_size or self.cfg.beam_size,
            "temperature": temperature,
            "word_timestamps": self.cfg.word_timestamps,
            "vad_filter": self.cfg.vad_filter,
            "vad_parameters": vad_params if self.cfg.vad_filter else None,
            # Disable previous-text conditioning to prevent single hallucinations from cascading across 30-60s
            "condition_on_previous_text": False,
            "no_speech_threshold": self.cfg.no_speech_threshold,
            "compression_ratio_threshold": 2.2,
            "log_prob_threshold": -1.0,
        }
        if prompt:
            transcribe_kwargs["initial_prompt"] = prompt
        if self.cfg.hallucination_silence_threshold > 0 and task != "translate":
            transcribe_kwargs["hallucination_silence_threshold"] = self.cfg.hallucination_silence_threshold

        raw_segments, info = model.transcribe(norm_samples, **transcribe_kwargs)

        detected_lang = str(getattr(info, "language", "") or "")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

        parsed_segments: list[TranscriptSegment] = []
        for seg in raw_segments:
            text = (seg.text or "").strip()
            s_start = round(max(0.0, float(seg.start)), 4)
            s_end = round(max(float(seg.start), float(seg.end)), 4)
            ns_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            if _is_whisper_silence_hallucination(text, s_end - s_start, ns_prob):
                continue

            words: list[TranscriptWord] = []
            for w in getattr(seg, "words", None) or []:
                w_prob = max(0.0, min(1.0, float(getattr(w, "probability", 0.0) or 0.0)))
                w_text = (w.word or "").strip()
                if not w_text:
                    continue
                words.append(
                    TranscriptWord(
                        word=w_text,
                        start=round(max(0.0, float(w.start)), 4),
                        end=round(max(float(w.start), float(w.end)), 4),
                        probability=round(w_prob, 4),
                    )
                )
            parsed_segments.append(
                TranscriptSegment(
                    track_index=audio_track_index,
                    track_role=track_role,
                    speaker_label=speaker_label,
                    start=s_start,
                    end=s_end,
                    text=text,
                    words=words,
                    avg_logprob=round(float(getattr(seg, "avg_logprob", 0.0) or 0.0), 4),
                    no_speech_prob=round(ns_prob, 4),
                    compression_ratio=round(
                        float(getattr(seg, "compression_ratio", 0.0) or 0.0), 4
                    ),
                    language="en" if task == "translate" else detected_lang,
                )
            )
        return parsed_segments, ("en" if task == "translate" else detected_lang), lang_prob

    def close(self) -> None:
        """Explicitly release CTranslate2 model handles and reclaim memory/VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        release_memory()
