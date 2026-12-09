# Master Project Context — Auto Video Editing AI

> **Status**: Active Baseline (Approved & Updated with Verified Environment Findings)
> **Last Updated**: 2026-12-09

## 1. Project Vision

Build a modular, local-first, multimodal AI-powered video editing application (**AI Video Director**) that integrates directly with **DaVinci Resolve Studio** to transform raw recordings (gameplay, tutorials, guides, commentary, shorts) into engaging, professionally edited, non-destructive timelines.

The system must go significantly beyond silence removal or loudness clipping. It combines acoustic, transcript, and visual signals to preserve narrative structure (setup → action → payoff), educational clarity, humor, and pacing — while separating video understanding, editorial reasoning, manifest validation, and deterministic execution.

## 2. Verified Hardware & Development Environment

Inspected directly on the target Windows machine prior to Phase 0:

| Component | Verified Value | Engineering Constraint |
| :--- | :--- | :--- |
| **OS** | Windows 11 Home 64-bit (`10.0.26300`) | Windows pathing & subprocess hygiene |
| **CPU** | 12th Gen Intel Core i5-12450HX (8 cores / 12 threads) | Parallel CPU preprocessing (FFmpeg, VAD, chunked prosody) |
| **System RAM** | 16 GB total (~3 GB typical free headroom) | Stream/chunk long recordings; never load full raw media into RAM |
| **GPU** | NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6144 MiB` VRAM, Driver `621.24`, CUDA `13.5`) + Intel UHD | Sequential GPU execution only; never run local AI models concurrently with Resolve |
| **Primary Drive (`C:`)** | 476 GB NVMe SSD (~34.6 GB free) | Low free-space guardrails required; paths must remain configurable |
| **Secondary Drive (`D:`)** | 3.7 TB External USB HDD (~1.9 TB free) | Available configurable overflow target for heavy media/caches if needed |
| **DaVinci Resolve** | DaVinci Resolve Studio `19.1.2.3` at `C:\Program Files\Blackmagic Design\DaVinci Resolve` | Never modify Resolve installation files; operate only in isolated test projects until authorized |
| **Python Architecture (Option B)** | Core/AI: `uv`-managed Python `3.12.13` (`.venv`)<br>Resolve Bridge: isolated `C:\Python314\python.exe` subprocess | `uv` standalone 3.12/3.13 crashes (`0xC0000005`) on `fusionscript.dll`; official `C:\Python314` loads cleanly (`ExitCode 0`) and guarantees VRAM isolation |
| **Repo & Workspace Layout** | Code, `.venv/`, and `workspace/` inside the project folder (all paths configurable) | `.gitignore` excludes `.venv/`, `workspace/`, raw media, and caches |

## 3. Core Architectural Principles

1. **Non-Destructive Editing**: Never modify, overwrite, or delete original footage. Verify source integrity where applicable.
2. **Strict Separation of Concerns**: Perception → Reasoning → **Validated Edit Decision Manifest** → Deterministic Execution → QA & Personalization. LLMs never execute raw Resolve commands.
3. **No LLM Frame Math**: LLMs select indexed atomic segments/events and editorial intents; deterministic code resolves exact frame-accurate rational boundaries snapped to VAD pauses, word timestamps, and scene cuts.
4. **Hybrid DaVinci Resolve Execution**: Combine the official Resolve Python Scripting API (project/bin/media management, markers, Fusion, rendering) with **OTIO / FCPXML** interchange (`ImportTimelineFromFile` / `Export`) and **Fusion templates / FFmpeg stems** for capabilities not exposed in the Edit-page Python API (keyframed zooms, transitions, audio ducking, animated captions).
5. **First-Class Multi-Track Audio**:
   - Raw recordings (e.g., OBS / ShadowPlay) frequently contain 2–6 embedded audio streams (Full Mix, Mic, Game, Discord, Music) or a single mixed track.
   - Phase 1 probes and demuxes every stream, auto-classifies track roles (with user override), and detects redundant `full_mix` tracks to prevent double transcription and phase-cancelled Resolve playback.
   - Isolated voice tracks (`mic`, `discord`) drive clean transcription, speaker attribution, and personal vocal baselines; `game` tracks drive combat/action intensity.
   - Resolve timelines map named tracks (`A1: Mic`, `A2: Game`, `A3: Discord`, `A4: SFX`, `A5: Memes`, `A6: BGM`) and support independent J/L-cut offsets and per-track mixing/ducking.
6. **Hardware & Privacy Guardrails**:
   - Subprocess-isolated GPU inference stages to ensure 100% VRAM reclamation before Resolve runs.
   - Explicit configurable data egress modes (`local_only` | `transcript_only` | `transcript_and_keyframes`); never upload full recordings without authorization.
   - Model-agnostic LLM provider abstraction (deferred until Phase 4/6).
7. **Honest Reporting & Independent Auditing**: Clearly distinguish implemented, tested, mocked, untested, and unsupported capabilities. Never present mocked tests as live Resolve integration evidence.

## 4. Supported Content Profiles & Immersion Guardrails (Configurable YAML)

- **Gameplay Highlights Mode**: Setup/action/payoff arcs, clutches, wins/losses, humor, reactions, contextual memes/SFX; trims loading screens and dead travel.
- **Immersive Gameplay / Let's Play Mode**: Preserves tension, atmosphere, cutscenes, stealth, and continuous combat sequences without jarring jump-cuts; trims only dead travel, loading screens, or idle menus.
- **Tutorial & Guide Mode**: Educational clarity, prerequisites, commands, demonstrations, on-screen info; avoids aggressive cuts or excessive memes.
- **Commentary & Reaction Mode**: Opinions, dialogue continuity, topic transitions, humor, appropriate reaction effects.
- **Shorts Mode**: Opening hooks, concise high-retention vertical storytelling, dynamic captions.

Every profile exposes explicit **pacing, immersion & creative taste guardrails** enforced across Phases 4–10 and learned from user feedback or reference edits in Phase 12:
- `pacing_style`: `immersive` | `balanced` | `fast` | `shorts`
- `min_shot_duration_seconds`: minimum uncut shot duration to prevent jarring micro-cuts.
- `max_cuts_per_minute`: hard ceiling on cut density per minute.
- `bridge_gap_seconds`: automatically bridges short gaps between kept segments uncut instead of inserting a jump-cut.
- `do_not_fragment` continuous-arc protection: visual/audio/transcript detectors tag in-game cutscenes, stealth/whisper tension, active boss/combat arcs, and tutorial command screens so the rough-cutter trims *around* them rather than chopping *inside* them.
- **Creative Taste Rules (Phases 9–10)**: configurable meme/SFX frequency ceilings (`max_memes_per_minute`, `meme_cooldown_seconds`), allowed/disallowed contexts (e.g., never place memes during cutscenes or tutorial steps), and zoom/overlay intensity limits.
- **Reference-Video Taste Profile Extraction (Phase 12)**: optional analyzer accepting 5+ user-supplied reference videos (past edits or favorite creators) to empirically measure cut cadence, shot-length distribution, silence tolerance, and effect burst density and auto-generate a reusable starter `profiles/<taste>.yaml`.

## 5. High-Level Pipeline

```text
Raw Video (Single- or Multi-Track Audio)
  → Media Ingestion, VFR Detection/Conform & Track Demux (Phase 1)
  → Parallel/Sequential Modality Analysis:
      - Speech Recognition & VAD per Voice Track (Phase 2)
      - Role-Specific Audio Intelligence (Phase 3)
      - Coarse-to-Fine Visual & Gameplay Intelligence (Phase 4)
  → Multimodal Feature Fusion & Candidate Highlights (Phase 5)
  → AI Story Director (Phase 6)
  → Structured Edit Decision Manifest & Deterministic Validation (Phase 7)
  → Isolated DaVinci Resolve Executor [Python API + OTIO/FCPXML] (Phase 0 / 7)
  → Subtitles, Memes/SFX, Creative Effects & Per-Track Audio Mixing (Phases 8–10)
  → Semantic QA & Bounded Self-Correction (Phase 11)
  → Timeline Diffing & Personalized Learning Engine (Phase 12)
  → UI, Orchestration, Optimization & Packaging (Phases 13–14)
```

## 6. Implementation Roadmap (Flexible Vertical Slice)

All 15 phases are preserved. Phases 5–7 are designed so optional modality signals degrade gracefully, enabling an early **Transcript-Driven Rough-Cut MVP validation** right after Phase 2 before plugging in Phase 3 Audio Intelligence and Phase 4 Visual/Gameplay Intelligence:

- **Stage A — Foundation**
  - **Phase 0 (V0.1)**: Project Foundation, Option B DaVinci Resolve Bridge, Multi-Track Inspection, 3-Clip Timeline Prototype & OTIO/FCPXML Validation.
  - **Phase 1**: Video Ingestion, FFprobe Metadata, VFR Handling, Multi-Track Audio Extraction & Role Classification.
- **Stage B — Multimodal Video Understanding**
  - **Phase 2**: Speech Recognition (`faster-whisper`) & Silero VAD per Voice Track *(unlocks optional thin rough-cut vertical slice)*.
  - **Phase 3**: Role-Specific Audio Intelligence (VAD-gated pitch/prosody, personal baseline, laughter/screams, game intensity).
  - **Phase 4**: Coarse-to-Fine Visual & Gameplay Intelligence (1–2 FPS scene/motion/HUD ROI + selective VLM keyframes).
  - **Phase 5**: Multimodal Feature Fusion & Ranked Candidate Highlights.
- **Stage C — Intelligent Editing**
  - **Phase 6**: AI Story Director (model-agnostic LLM, indexed-segment selection, hierarchical reasoning).
  - **Phase 7 (V0.3 MVP)**: Automatic Rough-Cut Editing, Manifest Validator (including deterministic technical QA), & Resolve Execution.
- **Stage D — Creative Editing**
  - **Phase 8**: Intelligent Subtitle Engine (SRT + Fusion `Text+` dynamic templates).
  - **Phase 9**: Meme & SFX Asset Library, Taste-Profile Frequency/Cooldown Rules & Context-Aware Retrieval.
  - **Phase 10 (V0.5)**: Creative Effects (OTIO/FCPXML/Fusion) & Per-Track Audio Mixing/Ducking.
- **Stage E — Autonomy & Personalization**
  - **Phase 11**: Editorial/Semantic Quality Assurance & Bounded Self-Correction.
  - **Phase 12 (V0.8)**: Personalized Editing Intelligence via Timeline Diffing, Preference Learning & Reference-Video Taste Profile Extraction.
- **Stage F — Product Development**
  - **Phase 13**: Application Interface & Orchestration.
  - **Phase 14 (V1.0)**: Optimization, Benchmarking, Packaging & Final Validation.

## 7. Phase Implementation & Audit Workflow

Every phase follows:
1. Review master context & prior reports → 2. Lock phase scope & acceptance criteria → 3. Implement strictly scoped phase → 4. Run unit & real-world validation tests → 5. Write phase implementation report in `docs/phase_reports/` → 6. Independent audit in `docs/audits/` (Critical/High/Medium/Low) → 7. Remediate & re-test → 8. Mark phase complete.
