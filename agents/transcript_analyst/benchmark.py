"""Hardware benchmarking utility for faster-whisper across local CUDA GPU and CPU."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from agents.transcript_analyst.transcriber import WhisperTranscriber
from agents.transcript_analyst.vad import load_mono_float32_wav
from core.config import AppConfig
from core.resource_manager import query_nvidia_gpu, release_memory
from schemas.phase2 import WhisperBenchmarkEntry, WhisperBenchmarkReport


def benchmark_whisper_hardware(
    wav_path: Path,
    config: AppConfig,
    project_root: Path,
    models: list[str] | None = None,
    devices: list[str] | None = None,
) -> WhisperBenchmarkReport:
    """Benchmark faster-whisper models sequentially on available hardware with VRAM cleanup."""
    resolved_wav = wav_path.resolve()
    samples, sample_rate = load_mono_float32_wav(resolved_wav)
    audio_duration = round((samples.size / sample_rate) if sample_rate > 0 else 0.0, 3)
    del samples
    release_memory()

    target_models = models or ["tiny", "small"]
    target_devices = devices or ["cuda", "cpu"]
    models_dir = config.workspace.models_dir(project_root)

    gpu_initial = query_nvidia_gpu()
    entries: list[WhisperBenchmarkEntry] = []

    for model_size in target_models:
        for req_device in target_devices:
            gpu_before = query_nvidia_gpu()
            vram_before = (
                (gpu_before.total_vram_mb - gpu_before.free_vram_mb)
                if gpu_before.available
                else None
            )
            transcriber = WhisperTranscriber(
                transcription_config=config.transcription,
                models_dir=models_dir,
                model_size=model_size,
                device=req_device,
                compute_type="auto",
            )
            try:
                t_start = time.perf_counter()
                transcriber.ensure_loaded()
                load_sec = transcriber.load_seconds
                result = transcriber.transcribe_track(
                    wav_path=resolved_wav,
                    audio_track_index=1,
                    track_role="unclassified",
                )
                total_sec = round(time.perf_counter() - t_start, 3)
                gpu_after = query_nvidia_gpu()
                vram_after = (
                    (gpu_after.total_vram_mb - gpu_after.free_vram_mb)
                    if gpu_after.available
                    else None
                )
                speedup = (
                    round(audio_duration / result.elapsed_seconds, 2)
                    if result.elapsed_seconds > 0
                    else 0.0
                )
                entries.append(
                    WhisperBenchmarkEntry(
                        model_size=model_size,
                        requested_device=req_device,
                        resolved_device=transcriber.selection.resolved_device,
                        compute_type=transcriber.selection.compute_type,
                        audio_duration_seconds=audio_duration,
                        load_seconds=load_sec,
                        transcribe_seconds=result.elapsed_seconds,
                        total_seconds=total_sec,
                        speedup_vs_realtime=speedup,
                        segments_found=len(result.segments),
                        words_found=result.word_count,
                        vram_before_mb=vram_before,
                        vram_after_mb=vram_after,
                        success=True,
                    )
                )
            except Exception as exc:
                entries.append(
                    WhisperBenchmarkEntry(
                        model_size=model_size,
                        requested_device=req_device,
                        resolved_device=transcriber.selection.resolved_device,
                        compute_type=transcriber.selection.compute_type,
                        audio_duration_seconds=audio_duration,
                        load_seconds=transcriber.load_seconds,
                        transcribe_seconds=0.0,
                        total_seconds=0.0,
                        speedup_vs_realtime=0.0,
                        segments_found=0,
                        words_found=0,
                        vram_before_mb=vram_before,
                        vram_after_mb=None,
                        success=False,
                        error=str(exc),
                    )
                )
            finally:
                transcriber.close()

    return WhisperBenchmarkReport(
        created_at=datetime.now(timezone.utc).isoformat(),
        sample_wav_path=str(resolved_wav),
        audio_duration_seconds=audio_duration,
        gpu_name=gpu_initial.name,
        results=entries,
    )
