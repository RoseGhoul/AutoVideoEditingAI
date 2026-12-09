"""Offline unit tests for Phase 6 AI Story Director, LLM provider guardrails, and chunking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.story_director.chunker import build_story_chunks, format_director_prompt
from agents.story_director.director import (
    apply_llm_editorial_response,
    build_offline_editorial_plan,
)
from agents.story_director.pipeline import (
    direct_story,
    load_cached_editorial_plan,
    save_editorial_plan,
)
from core.config import AppConfig, StoryDirectorConfig, get_project_root
from core.profile_loader import load_editing_profile
from integrations.llm.base import LlmError, LlmProvider, LlmResponse, extract_json_object
from integrations.llm.providers import (
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    OllamaStatus,
    OpenAICompatibleProvider,
    create_llm_provider,
)
from schemas.phase5 import (
    CandidateHighlight,
    ModalityScoreBreakdown,
    MultimodalFusionManifest,
    TrimCandidate,
)


def _make_sample_fusion(
    cache_dir: Path,
    duration_seconds: float = 180.0,
    candidates: list[CandidateHighlight] | None = None,
    trims: list[TrimCandidate] | None = None,
) -> MultimodalFusionManifest:
    default_cands = [
        CandidateHighlight(
            candidate_id="H0001",
            rank=1,
            start_seconds=10.0,
            end_seconds=45.0,
            core_start_seconds=20.0,
            core_end_seconds=35.0,
            score=0.92,
            confidence=0.88,
            action="keep",
            do_not_fragment=True,
            modalities_present=["transcript", "audio", "visual"],
            breakdown=ModalityScoreBreakdown(
                vocal_excitement=0.85,
                visual_activity=0.9,
                transcript_importance=0.8,
            ),
            explanation="Boss fight clutch with vocal reaction",
            transcript_excerpt="Let's go! Finally beat this boss!",
        ),
        CandidateHighlight(
            candidate_id="H0002",
            rank=2,
            start_seconds=65.0,
            end_seconds=95.0,
            core_start_seconds=75.0,
            core_end_seconds=85.0,
            score=0.74,
            confidence=0.72,
            action="keep",
            do_not_fragment=False,
            modalities_present=["transcript", "visual"],
            breakdown=ModalityScoreBreakdown(
                vocal_excitement=0.5,
                visual_activity=0.7,
                transcript_importance=0.7,
            ),
            explanation="Funny banter and item discovery",
            transcript_excerpt="Wait what is this hidden chest over here?",
        ),
        CandidateHighlight(
            candidate_id="H0003",
            rank=3,
            start_seconds=120.0,
            end_seconds=145.0,
            core_start_seconds=128.0,
            core_end_seconds=136.0,
            score=0.48,
            confidence=0.41,
            action="keep",
            do_not_fragment=False,
            modalities_present=["audio"],
            breakdown=ModalityScoreBreakdown(vocal_excitement=0.4),
            explanation="Mild ambient reaction",
            transcript_excerpt="",
        ),
    ]
    default_trims = [
        TrimCandidate(
            trim_id="T0001",
            start_seconds=46.0,
            end_seconds=63.0,
            reason="Loading screen / static menu (17.0s)",
            confidence=0.90,
        )
    ]
    return MultimodalFusionManifest(
        media_id="test_media_001",
        created_at="2026-01-01T00:00:00Z",
        source_path="sample.mp4",
        working_video_path="sample.mp4",
        duration_seconds=duration_seconds,
        profile_name="gameplay",
        pacing_style="balanced",
        modalities_available=["transcript", "audio", "visual"],
        candidates=candidates if candidates is not None else default_cands,
        trim_candidates=trims if trims is not None else default_trims,
        protected_arc_count=1,
        estimated_keep_seconds=90.0,
        estimated_keep_ratio=0.5,
        cache_dir=str(cache_dir),
    )


class _FakeLlmProvider(LlmProvider):
    name = "fake_llm"
    is_local = True

    def __init__(self, payload: dict[str, Any] | None = None, fail_with: str | None = None) -> None:
        self.model = "fake-model-1"
        self._payload = payload or {}
        self._fail_with = fail_with
        self.calls = 0

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LlmResponse:
        self.calls += 1
        if self._fail_with:
            raise LlmError(self._fail_with)
        return LlmResponse(
            provider=self.name,
            model=self.model,
            is_local=True,
            raw_text="{}",
            parsed_json=self._payload,
        )


@pytest.mark.unit
def test_extract_json_object_variants() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    fenced = 'Sure! Here is your JSON:\n```json\n{"narrative_summary": "ok", "decisions": []}\n```'
    assert extract_json_object(fenced)["narrative_summary"] == "ok"
    prose = 'Leading text {"k": "v"} trailing text'
    assert extract_json_object(prose) == {"k": "v"}
    with pytest.raises(LlmError):
        extract_json_object("no json braces here")


@pytest.mark.unit
def test_provider_factory_privacy_and_ollama_guardrails() -> None:
    cfg = StoryDirectorConfig()

    # Default offline
    prov, notice = create_llm_provider(cfg, privacy_mode="local_only", provider_override="offline")
    assert prov is None and notice is None

    # Cloud blocked under local_only
    for cloud in ("gemini", "openai", "anthropic"):
        prov, notice = create_llm_provider(
            cfg,
            privacy_mode="local_only",
            provider_override=cloud,
            env={"GEMINI_API_KEY": "k", "OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "k"},
        )
        assert prov is None
        assert notice is not None and "blocked by privacy policy" in notice

    # Remote Ollama blocked under local_only
    remote_cfg = StoryDirectorConfig(ollama_base_url="http://10.0.0.5:11434")
    prov, notice = create_llm_provider(
        remote_cfg,
        privacy_mode="local_only",
        provider_override="ollama",
    )
    assert prov is None
    assert notice is not None and "blocked by privacy policy" in notice

    # Localhost Ollama allowed under local_only when running with a pulled model
    prov, notice = create_llm_provider(
        cfg,
        privacy_mode="local_only",
        provider_override="ollama",
        ollama_status_override=OllamaStatus(running=True, models=["qwen2.5:3b"]),
    )
    assert isinstance(prov, OllamaProvider)
    assert prov.is_local is True
    assert prov.model == "qwen2.5:3b"
    assert notice is None

    # Localhost Ollama graceful fallback when stopped or empty
    prov, notice = create_llm_provider(
        cfg,
        privacy_mode="local_only",
        provider_override="ollama",
        ollama_status_override=OllamaStatus(running=False, models=[]),
    )
    assert prov is None and notice is not None and "not reachable" in notice

    prov, notice = create_llm_provider(
        cfg,
        privacy_mode="local_only",
        provider_override="ollama",
        ollama_status_override=OllamaStatus(running=True, models=[]),
    )
    assert prov is None and notice is not None and "no models are pulled" in notice

    # Localhost OpenAI-compatible server allowed under local_only
    local_oai_cfg = StoryDirectorConfig(openai_base_url="http://127.0.0.1:1234/v1")
    prov, notice = create_llm_provider(
        local_oai_cfg,
        privacy_mode="local_only",
        provider_override="openai",
        env={},
    )
    assert isinstance(prov, OpenAICompatibleProvider)
    assert prov.is_local is True
    assert notice is None

    # Cloud providers work when privacy opted-in + key set
    prov_g, notice_g = create_llm_provider(
        cfg,
        privacy_mode="transcript_only",
        provider_override="gemini",
        env={"GEMINI_API_KEY": "test-key"},
    )
    assert isinstance(prov_g, GeminiProvider) and notice_g is None

    prov_a, notice_a = create_llm_provider(
        cfg,
        privacy_mode="transcript_only",
        provider_override="anthropic",
        env={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert isinstance(prov_a, AnthropicProvider) and notice_a is None


@pytest.mark.unit
def test_hierarchical_chunking_for_two_hour_vod(tmp_path: Path) -> None:
    fusion = _make_sample_fusion(tmp_path, duration_seconds=7200.0)
    chunks = build_story_chunks(fusion, chunk_minutes=10.0)
    assert len(chunks) == 12
    assert chunks[0].start_seconds == 0.0
    assert chunks[-1].end_seconds == 7200.0
    assert "H0001" in chunks[0].candidate_ids
    assert "T0001" in chunks[0].trim_ids

    profile = load_editing_profile("gameplay", get_project_root())
    sys_p, usr_p = format_director_prompt(fusion, profile, chunks, target_duration_seconds=600.0)
    assert "source_ref_id" in sys_p
    assert "H0001" in usr_p and "T0001" in usr_p


@pytest.mark.unit
def test_offline_director_decisions_and_target_duration(tmp_path: Path) -> None:
    root = get_project_root()
    gameplay = load_editing_profile("gameplay", root)
    fusion = _make_sample_fusion(tmp_path)

    # Without target duration: H0001 keep, H0002 keep, H0003 review (conf 0.41 < 0.52), T0001 remove
    plan = build_offline_editorial_plan(fusion, gameplay)
    by_ref = {d.source_ref_id: d for d in plan.decisions}
    assert plan.director_mode == "offline_deterministic"
    assert by_ref["H0001"].decision == "keep"
    assert by_ref["H0002"].decision == "keep"
    assert by_ref["H0003"].decision == "review"
    assert by_ref["T0001"].decision == "remove"

    # With 50s target duration: H0001 (35s protected) kept full, H0002 shortened to ~15s, H0003 removed
    tight_plan = build_offline_editorial_plan(fusion, gameplay, target_duration_seconds=50.0)
    tight_ref = {d.source_ref_id: d for d in tight_plan.decisions}
    assert tight_ref["H0001"].decision == "keep"
    assert tight_ref["H0002"].decision == "shorten"
    assert tight_ref["H0002"].planned_duration_seconds <= 16.0
    assert tight_ref["H0003"].decision == "remove"
    assert tight_plan.planned_output_duration_seconds <= 51.0

    # Tutorial profile preserves low-confidence explanations instead of flagging review
    tutorial = load_editing_profile("tutorial", root)
    tut_plan = build_offline_editorial_plan(fusion, tutorial)
    tut_ref = {d.source_ref_id: d for d in tut_plan.decisions}
    assert tut_ref["H0003"].decision == "keep"
    assert tut_ref["H0003"].beat_role == "explanation"


@pytest.mark.unit
def test_offline_director_immersive_protection(tmp_path: Path) -> None:
    root = get_project_root()
    immersive = load_editing_profile("immersive_gameplay", root)
    long_arc = CandidateHighlight(
        candidate_id="H0001",
        rank=1,
        start_seconds=0.0,
        end_seconds=120.0,
        core_start_seconds=30.0,
        core_end_seconds=90.0,
        score=0.95,
        confidence=0.90,
        action="keep",
        do_not_fragment=True,
        modalities_present=["transcript", "audio", "visual"],
        explanation="Continuous boss arc",
    )
    inner_loading = TrimCandidate(
        trim_id="T0001",
        start_seconds=50.0,
        end_seconds=60.0,
        reason="Brief loading screen",
        confidence=0.85,
    )
    fusion = _make_sample_fusion(tmp_path, duration_seconds=120.0, candidates=[long_arc], trims=[inner_loading])
    plan = build_offline_editorial_plan(fusion, immersive, target_duration_seconds=45.0)
    by_ref = {d.source_ref_id: d for d in plan.decisions}
    assert by_ref["H0001"].decision == "keep"
    assert by_ref["H0001"].planned_duration_seconds == 120.0
    assert by_ref["T0001"].decision == "review"
    assert any("do_not_fragment" in w for w in plan.warnings)


@pytest.mark.unit
def test_llm_response_validation_hallucination_rejection_and_fallback(tmp_path: Path) -> None:
    root = get_project_root()
    gameplay = load_editing_profile("gameplay", root)
    fusion = _make_sample_fusion(tmp_path)
    offline = build_offline_editorial_plan(fusion, gameplay)

    # LLM tries to shorten protected H0001, removes H0002, and hallucinates H9999
    fake_payload = {
        "narrative_summary": "Tight boss highlight cut.",
        "decisions": [
            {
                "source_ref_id": "H0001",
                "decision": "shorten",
                "beat_role": "climax",
                "shorten_ratio": 0.5,
                "reason": "Trim intro",
            },
            {
                "source_ref_id": "H0002",
                "decision": "remove",
                "beat_role": "filler",
                "reason": "Off-topic banter",
            },
            {
                "source_ref_id": "H9999",
                "decision": "keep",
                "beat_role": "hook",
                "reason": "Hallucinated ID",
            },
        ],
    }
    merged = apply_llm_editorial_response(
        offline_plan=offline,
        llm_payload=fake_payload,
        fusion=fusion,
        profile=gameplay,
        provider_name="ollama",
        model_name="qwen2.5:3b",
    )
    by_ref = {d.source_ref_id: d for d in merged.decisions}
    assert merged.director_mode == "llm_assisted"
    assert merged.llm_provider == "ollama"
    assert by_ref["H0001"].decision == "keep"  # protected from accidental shorten
    assert by_ref["H0002"].decision == "remove"
    assert "H9999" not in by_ref
    assert any("H9999" in w for w in merged.warnings)

    # Direct pipeline fallback when fake provider raises LlmError
    failing_provider = _FakeLlmProvider(fail_with="Simulated timeout")
    plan = direct_story(
        source_path=tmp_path / "dummy.mp4",
        config=AppConfig(),
        project_root=root,
        profile_name="gameplay",
        fusion_manifest=fusion,
        llm_provider_instance=failing_provider,
        force=True,
    )
    assert failing_provider.calls == 1
    assert plan.director_mode == "offline_deterministic"
    assert any("fell back cleanly" in w for w in plan.warnings)


@pytest.mark.unit
def test_editorial_plan_cache_hit_and_invalidation(tmp_path: Path) -> None:
    root = get_project_root()
    gameplay = load_editing_profile("gameplay", root)
    fusion = _make_sample_fusion(tmp_path)
    plan = build_offline_editorial_plan(fusion, gameplay, target_duration_seconds=60.0, user_instruction="keep boss")
    save_editorial_plan(plan)

    hit = load_cached_editorial_plan(
        media_cache_dir=tmp_path,
        expected_media_id="test_media_001",
        expected_profile_name="gameplay",
        expected_provider="offline",
        expected_target_duration=60.0,
        expected_instruction="keep boss",
    )
    assert hit is not None and hit.cache_hit is True

    # Different target duration invalidates cache
    miss_dur = load_cached_editorial_plan(
        media_cache_dir=tmp_path,
        expected_media_id="test_media_001",
        expected_profile_name="gameplay",
        expected_provider="offline",
        expected_target_duration=45.0,
        expected_instruction="keep boss",
    )
    assert miss_dur is None

    # Different provider invalidates cache
    miss_prov = load_cached_editorial_plan(
        media_cache_dir=tmp_path,
        expected_media_id="test_media_001",
        expected_profile_name="gameplay",
        expected_provider="ollama",
        expected_target_duration=60.0,
        expected_instruction="keep boss",
    )
    assert miss_prov is None
