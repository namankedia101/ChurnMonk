"""CLI entrypoint to build the ChurnMonk RAG index and verify grounded retrieval."""

from __future__ import annotations

from churnmonk.config import get_config
from churnmonk.genai.rag import RetentionRAGAssistant
from churnmonk.logging_config import setup_logging

SAMPLE_QUESTIONS: tuple[str, ...] = (
    "When should payment recovery be prioritized?",
    "How is monthly churn rate calculated and what is the denominator?",
    "What is the difference between churn risk and causal uplift?",
    "Why are recent cancelers excluded from automated discounts?",
)


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)

    assistant = RetentionRAGAssistant(config=cfg)
    stats = assistant.build_index()

    print("\n=== ChurnMonk RAG Knowledge Index Built ===")
    print(f"Documents indexed : {', '.join(stats['documents_indexed'])}")
    print(f"Total chunks      : {stats['n_chunks']} (embedding dims: {stats['embedding_dims']})")
    print(f"Persisted index   : {stats['index_path']}")
    print(f"LLM live creds?   : {assistant.llm.has_live_credentials()} (provider={assistant.llm.provider})")

    print("\n=== Sample Grounded RAG Verification ===")
    for q in SAMPLE_QUESTIONS:
        res = assistant.answer(q, top_k=2)
        print(f"\nQ: {q}")
        print(
            f"   [provider={res.provider} | conf={res.confidence} | "
            f"grounded={res.is_grounded} | {res.latency_ms} ms]"
        )
        print(f"   Sources: {res.cited_sources}")
        print(f"   Answer : {res.answer[:240]}...")


if __name__ == "__main__":
    main()
