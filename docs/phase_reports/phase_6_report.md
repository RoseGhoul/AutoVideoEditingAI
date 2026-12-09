# Phase 6 Implementation Report — AI Story Director

- **Phase**: Phase 6 — AI Story Director (Stage C: Intelligent Editing)
- **Date**: 2026-12-09
- **Status**: `implemented_awaiting_review`

---

## 1. Phase Objective

Build the **AI Story Director** to transform Phase 5's ranked multimodal highlights and trim zones into a validated, explainable `EditorialPlanManifest` supporting:

1. **Offline-first deterministic directing** (zero API keys, zero cloud dependencies, instant execution).
2. **Model-agnostic LLM integration** with **first-class local Ollama support** (`http://127.0.0.1:11434`) plus zero-SDK HTTP/JSON adapters for Gemini, OpenAI-compatible (cloud or local), and Anthropic APIs.
3. **Strict privacy guardrails**: under `privacy.data_egress_mode: "local_only"`, only `offline`, localhost `ollama`, and localhost OpenAI-compatible servers are allowed; all remote/cloud endpoints are blocked with a clear warning and safe fallback.
4. **Indexed-ID LLM safety**: LLMs select only existing Phase 5 IDs (`H0001`, `T0001`), never raw timestamps or Resolve commands; hallucinated IDs are rejected cleanly and `do_not_fragment` arcs are protected against accidental fragmentation.
5. **Multi-hour VOD hierarchical chunking**, target-duration budget shaping (`keep` / `shorten` / `remove` / `review`), profile-specific pacing/immersion adherence, and persistent caching.

---

## 2. Files Created & Modified

### Created
- `schemas/phase6.py` — `StoryChunkSummary`, `EditorialSegmentDecision`, `EditorialPlanManifest`.
- `integrations/llm/__init__.py`
- `integrations/llm/base.py` — `LlmError`, `LlmResponse`, `LlmProvider` ABC, resilient `extract_json_object`.
- `integrations/llm/providers.py` — `OllamaStatus`, `probe_ollama`, `OllamaProvider`, `GeminiProvider`, `OpenAICompatibleProvider`, `AnthropicProvider`, and privacy-enforcing `create_llm_provider` factory.
- `agents/story_director/__init__.py`
- `agents/story_director/chunker.py` — `build_story_chunks` (multi-hour VOD hierarchical partitioning) and `format_director_prompt` (indexed-ID JSON prompt builder).
- `agents/story_director/director.py` — `build_offline_editorial_plan`, `_shorten_around_core`, `apply_llm_editorial_response`, and cut-density budget validation.
- `agents/story_director/pipeline.py` — `direct_story`, `load_cached_editorial_plan`, `save_editorial_plan`.
- `tests/unit/test_phase6_story_director.py` — 7 offline unit tests covering JSON extraction, privacy/Ollama guardrails, 2-hour VOD chunking, deterministic target-duration shaping, immersive protection, LLM hallucination rejection/fallback, and cache invalidation.
- `tests/integration/test_phase6_director_live.py` — Live integration test on real sample footage verifying cold planning and cache hits.
- `docs/phase_reports/phase_6_report.md` — This report.

### Modified
- `config/default.yaml` & `core/config.py` — Added `StoryDirectorConfig` (`provider`, `model`, `ollama_base_url`, `ollama_default_model`, `openai_base_url`, `chunk_minutes`, `review_confidence_threshold`, `temperature`, `timeout_seconds`) + env overrides (`AVE_LLM_PROVIDER`, `AVE_LLM_MODEL`, `AVE_OLLAMA_BASE_URL`, `AVE_DATA_EGRESS_MODE`).
- `main.py` — Added `direct` CLI subcommand and local Ollama probe display in `check-env`.
- `.env.example` — Documented optional Phase 6 LLM/Ollama and privacy environment variables (no secrets).
- `docs/project_state.md` & `README.md` — Updated project tracker and CLI quick start.

---

## 3. Dependencies Introduced

- **None** — all LLM adapters (`OllamaProvider`, `GeminiProvider`, `OpenAICompatibleProvider`, `AnthropicProvider`) use Python's stdlib `urllib.request` + `json`, keeping `.venv` lean and avoiding provider SDK bloat.

---

## 4. Architecture Decisions

1. **Offline-First + Local Ollama + Pluggable Cloud Adapters**:
   - The deterministic Story Director always runs first so a valid, explainable fallback plan is guaranteed in `< 0.05s` even if a local or cloud LLM fails, times out, or returns malformed JSON.
   - Local Ollama (`OllamaProvider`) connects to `http://127.0.0.1:11434/api/chat` in native JSON mode (`"format": "json"`) and is explicitly permitted under `privacy.data_egress_mode: "local_only"`.
2. **No Raw Timestamps from LLMs**:
   - LLMs never generate raw timestamps or DaVinci Resolve commands. They return decisions keyed strictly by Phase 5 IDs (`H0001`, `T0001`). Unknown/hallucinated IDs are dropped with a warning, and `shorten` uses a bounded `shorten_ratio` (`0.3`–`0.9`) centered around the deterministic core action peak while respecting `min_shot_duration_seconds` and `do_not_fragment`.
3. **Hierarchical VOD Chunking**:
   - Recordings are partitioned into configurable chunks (`chunk_minutes: 10.0` default; e.g., 12 chunks for a 2-hour VOD) so both deterministic planning and LLM prompts stay bounded in context length.
4. **Disk-Safe Ollama Recommendation**:
   - Because `C:` currently has ~`22.8 GB` free while `D:` has ~`1.9 TB` free, both the fallback warning and documentation recommend setting `OLLAMA_MODELS=D:\OllamaModels` before pulling local models (`qwen2.5:3b` ~2 GB or `qwen2.5:7b` ~4.7 GB).

---

## 5. Tests Performed & Actual Results

### 5.1 Automated Offline Unit Tests (`uv run pytest -m unit -v`)
- **Result**: **`55 passed`** (including **7 new Phase 6 unit tests**, `0 failed`, `4.26s`).
- Verified:
  - `extract_json_object` across plain JSON, markdown code fences, prose-wrapped JSON, and invalid text errors.
  - Privacy enforcement: `local_only` blocks `gemini`, cloud `openai`, `anthropic`, and remote Ollama (`http://10.0.0.5:11434`), while allowing `offline`, localhost `ollama`, and localhost OpenAI-compatible servers (`http://127.0.0.1:1234/v1`).
  - Graceful Ollama fallback when server is stopped or has no models pulled.
  - Hierarchical 2-hour (`7200s`) VOD chunking (`12` chunks) and prompt formatting.
  - Deterministic `keep` / `shorten` / `remove` / `review` decisions, target-duration budget shaping, `tutorial` explanation preservation, and `immersive_gameplay` `do_not_fragment` protection.
  - LLM hallucination rejection (`H9999` dropped with warning), `do_not_fragment` protection against unintended LLM shortening, and `LlmError` fallback to deterministic offline plan.
  - Cache hit & invalidation on target-duration or provider changes.

### 5.2 Live Integration Test (`uv run pytest tests/integration/test_phase6_director_live.py -v`)
- **Result**: **`1 passed`** (`2.87s`) — verified cold planning and cache hit on `workspace/samples/2026-11-08 22-06-45.mp4`.

### 5.3 Live End-to-End CLI Validation on Real Dark Souls 2 Footage (`D:\YT Vods\DS2\2026-10-16 02-09-46.mp4`, `138.8s`)

| Run Configuration | Mode | Planned Output | Compression | Decisions (`keep / shorten / remove / review`) | Cuts/min | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `--profile gameplay` | `offline_deterministic` | `79.6s` | `57.4%` | `6 / 0 / 2 / 0` | `3.8` (within budget) | Removed both `13.5s` & `23.0s` loading screens |
| `--profile gameplay --target-duration 45` | `offline_deterministic` | `45.0s` | `32.4%` | `2 / 1 / 5 / 0` | `2.7` (within budget) | Hit `45.0s` target exactly; shortened `#3` (`14.5s -> 4.9s`) around peak |
| `--profile immersive_gameplay` | `offline_deterministic` | `138.8s` | `100.0%` | `1 / 0 / 0 / 2` | `0.0` (within budget) | Preserved uncut `[DO_NOT_FRAGMENT]` arc; flagged loading screens as optional `REVIEW` |
| `--profile shorts` | `offline_deterministic` | `13.5s` | `9.7%` | `2 / 0 / 2 / 0` | `4.4` (within budget) | Selected `10.0s` hook + `3.5s` outro peak |
| `--profile gameplay --provider ollama` | fallback to offline | `79.6s` | `57.4%` | `6 / 0 / 2 / 0` | `3.8` | Probed `127.0.0.1:11434`, emitted actionable Ollama setup warning, fell back cleanly |
| `--profile gameplay --provider gemini` | privacy-blocked fallback | `79.6s` | `57.4%` | `6 / 0 / 2 / 0` | `3.8` | Blocked under `local_only` privacy policy and fell back cleanly |

### 5.4 Environment Check (`uv run python main.py check-env`)
- Confirmed `Local Ollama: NOT RUNNING (http://127.0.0.1:11434) — Story Director defaults cleanly to 'offline'` and `Privacy Mode: local_only` with zero slowdown.

---

## 6. Acceptance Criteria Status

| Criterion | Status |
| --- | --- |
| Model-agnostic LLM provider interface (`offline`, `ollama`, `gemini`, `openai`, `anthropic`) | **PASS** |
| First-class local Ollama support allowed under `local_only` privacy policy | **PASS** (unit-verified; live Ollama execution pending user installing Ollama locally) |
| Offline-first deterministic Story Director classifying `keep`, `shorten`, `remove`, `review` | **PASS** |
| Preserves `do_not_fragment` arcs, tutorial explanations, and target duration budgets | **PASS** |
| Hierarchical multi-hour VOD chunking & explainable decisions | **PASS** |
| Strict indexed-ID validation & safe fallback on LLM errors | **PASS** |
| Automated unit + live integration tests and real footage validation | **PASS** |

---

## 7. Known Limitations & Honest Disclosure

- **Local Ollama Not Yet Installed on Host**: `OllamaProvider` and `probe_ollama` are implemented and verified in unit tests (and fallback behavior was live-tested via CLI), but live inference against a running Ollama daemon has not been executed yet because Ollama is not installed on this Windows host. Once installed (`winget install Ollama.Ollama`, `OLLAMA_MODELS=D:\OllamaModels`, `ollama pull qwen2.5:3b`), `uv run python main.py direct --video "<path>" --provider ollama` will automatically engage local LLM directing.
- **No Timeline Execution Yet**: Phase 6 produces the structured `EditorialPlanManifest` only; frame-accurate Edit Decision Manifest translation and automated DaVinci Resolve Studio rough-cut timeline construction are scheduled for **Phase 7 (V0.3 Core MVP)**.

---

## 8. Recommended Next Steps

1. Review & commit Phase 6 to `origin/main`.
2. Optionally install local Ollama (`OLLAMA_MODELS=D:\OllamaModels` + `ollama pull qwen2.5:3b`) if you want local semantic LLM directing on top of the deterministic offline planner.
3. Proceed to **Phase 7: Automatic Rough-Cut Editing (Milestone V0.3 — Core MVP)** to translate `EditorialPlanManifest` into a frame-accurate, validated Edit Decision Manifest and build real editable multi-track rough-cut timelines inside **DaVinci Resolve Studio**.
