"""Unit tests for ChurnMonk pluggable LLMClient and RAG Knowledge Assistant."""

from __future__ import annotations

import json
from pathlib import Path

from churnmonk.config import load_config
from churnmonk.genai.client import LLMClient
from churnmonk.genai.rag import RetentionRAGAssistant


def test_llm_client_mock_fallback_and_telemetry(tmp_path: Path) -> None:
    telemetry = tmp_path / "genai_telemetry.jsonl"
    client = LLMClient(provider_override="mock", telemetry_path=telemetry)

    resp = client.generate(
        system_prompt="You are a test assistant.",
        user_prompt="Summarize churn.",
        prompt_version="test_v1",
        task_name="unit_test",
        fallback_text='{"ok": true}',
        json_mode=True,
    )
    assert resp.used_fallback is True
    assert resp.provider == "mock"
    assert resp.text == '{"ok": true}'
    assert telemetry.exists()

    logged = json.loads(telemetry.read_text(encoding="utf-8").strip())
    assert logged["prompt_version"] == "test_v1"
    assert logged["task_name"] == "unit_test"
    assert logged["input_tokens"] > 0


def test_rag_index_retrieval_citations_and_out_of_scope_refusal(tmp_path: Path) -> None:
    cfg = load_config()
    client = LLMClient(
        config=cfg,
        provider_override="mock",
        telemetry_path=tmp_path / "telemetry.jsonl",
    )
    assistant = RetentionRAGAssistant(
        config=cfg,
        index_path=tmp_path / "rag_index.joblib",
        llm_client=client,
    )

    stats = assistant.build_index()
    assert stats["n_chunks"] >= 10

    # 1. Domain query: payment recovery -> must retrieve retention_interventions.md
    res_pay = assistant.answer("When should payment recovery be prioritized?")
    assert res_pay.is_grounded is True
    assert res_pay.confidence in ("high", "medium")
    assert any("retention_interventions.md" in s for s in res_pay.cited_sources)

    # 2. Domain query: churn vs uplift -> must retrieve experimentation_uplift_guide.md
    res_upl = assistant.answer("What is the difference between churn risk and causal uplift?")
    assert res_upl.is_grounded is True
    assert any("experimentation_uplift_guide.md" in s for s in res_upl.cited_sources)

    # 3. Out-of-scope query -> must cleanly refuse without hallucinating
    res_oos = assistant.answer("What is the best recipe for butter chicken in Delhi?")
    assert res_oos.confidence == "out_of_scope"
    assert res_oos.cited_sources == []
    assert res_oos.is_grounded is True
