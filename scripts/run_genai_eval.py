"""CLI entrypoint to run ChurnMonk's GenAI pipeline demo and evaluation harness."""

from __future__ import annotations

import argparse

from churnmonk.config import get_config
from churnmonk.genai.briefs import CustomerBriefGenerator
from churnmonk.genai.copilot import BusinessAnalystCopilot
from churnmonk.genai.evaluation import run_genai_evaluation
from churnmonk.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ChurnMonk RAG, Retention Briefs, and Safe Analyst Copilot."
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "openai", "groq", "mock"),
        default=None,
        help="Optional LLM provider override (defaults to configs/base.yaml / .env).",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    report = run_genai_evaluation(config=cfg, provider_override=args.provider)
    m = report["summary_metrics"]

    print("\n" + "=" * 78)
    print("  CHURNMONK PHASE 7 — GENAI EVALUATION & SAFETY BENCHMARK")
    print("=" * 78)
    print(f"Configured Provider     : {report['provider_configured']} (live={report['live_credentials_active']})")
    print(f"RAG Retrieval Accuracy  : {m['rag_retrieval_accuracy'] * 100:.1f}%")
    print(f"RAG Groundedness Rate   : {m['rag_groundedness_rate'] * 100:.1f}%")
    print(f"Brief Schema Validity   : {m['brief_schema_validity_rate'] * 100:.1f}%")
    print(f"Brief Grounding/Discl.  : {m['brief_grounding_rate'] * 100:.1f}%")
    print(f"Copilot Intent Accuracy : {m['copilot_intent_accuracy'] * 100:.1f}%")
    print(f"Copilot SQL Safety Rate : {m['copilot_sql_safety_rate'] * 100:.1f}%")
    print(f"Average Latency         : {m['avg_latency_ms']:.2f} ms")
    print(f"Total Eval Cost         : ${m['total_eval_cost_usd']:.6f} USD")

    # Show 1 live sample brief and 2 live copilot Q&As
    sample_msno = report["brief_cases"][0]["msno"]
    brief = CustomerBriefGenerator(config=cfg).generate_brief(sample_msno)
    print(f"\n=== Sample Customer Retention Brief ({brief.msno}) ===")
    print(f"Risk Summary  : {brief.narrative.churn_risk_summary}")
    print(f"Value Assess. : {brief.narrative.customer_value_assessment}")
    print(f"Action        : {brief.narrative.recommended_intervention}")
    print(f"Rationale     : {brief.narrative.business_rationale}")
    print(f"Limitations   : {brief.narrative.uncertainty_and_limitations}")

    copilot = BusinessAnalystCopilot(config=cfg)
    print("\n=== Sample Read-Only Analyst Copilot Outputs ===")
    for q in (
        "Which intervention generated the highest incremental profit?",
        "How much budget was allocated to discounts?",
    ):
        ans = copilot.ask(q)
        print(f"\nQ: {q}")
        print(f"   Intent: {ans.detected_intent} | Source: {ans.sources}")
        print(f"   Answer: {ans.answer}")


if __name__ == "__main__":
    main()
