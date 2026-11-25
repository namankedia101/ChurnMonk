"""RAG-Based Retention Knowledge Assistant (Module G — Part B).

Implements the complete source-grounded retrieval pipeline over `knowledge_base/`:
  1. Markdown ingestion & heading-aware chunking
  2. Dense L2-normalized vector embeddings (TF-IDF SVD/bag-of-ngrams locally on CPU,
     zero heavy PyTorch downloads) persisted into `artifacts/rag_index.joblib`
  3. Cosine semantic retrieval with relevance threshold & out-of-scope refusal
  4. Prompt-versioned context assembly & Pydantic-validated `RAGAnswer` with citations
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from churnmonk.config import AppConfig, get_config
from churnmonk.genai.client import LLMClient

logger = logging.getLogger("churnmonk.genai.rag")

RAG_PROMPT_VERSION = "rag_assistant_v1.0"

_RAG_SYSTEM_PROMPT = (
    "You are ChurnMonk's Retention Knowledge Assistant. Answer the user's question "
    "STRICTLY using the provided knowledge-base excerpts. "
    "Cite every claim inline using [source_file :: section]. "
    "If the excerpts do not contain the answer, clearly state that the knowledge base "
    "does not cover this topic. Never invent metrics, policies, or SQL queries. "
    "Respond ONLY as valid JSON with keys: answer (string), cited_sources (list of strings), "
    "confidence (one of: high, medium, low, out_of_scope)."
)


class DocumentChunk(BaseModel):
    """A single indexed section chunk from the retention knowledge base."""

    chunk_id: str
    source_file: str
    section_title: str
    content: str


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its cosine similarity score."""

    chunk_id: str
    source_file: str
    section_title: str
    content: str
    score: float


class RAGAnswer(BaseModel):
    """Pydantic-validated, source-grounded answer returned by the RAG assistant."""

    question: str
    answer: str
    cited_sources: list[str] = Field(default_factory=list)
    confidence: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    is_grounded: bool
    prompt_version: str
    provider: str
    latency_ms: float
    estimated_cost_usd: float


def chunk_markdown_document(path: Path, max_chars: int = 900) -> list[DocumentChunk]:
    """Split a Markdown file along `## ` headings, sub-chunking long sections safely."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    sections = re.split(r"(?m)^(?=##\s+)", raw)
    chunks: list[DocumentChunk] = []
    idx = 0

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        first_line = lines[0].lstrip("#").strip() if lines else path.stem
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else sec
        if not body:
            continue

        # Sub-split long sections by paragraph while keeping heading context
        if len(body) <= max_chars:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.stem}_{idx:03d}",
                    source_file=path.name,
                    section_title=first_line,
                    content=f"{first_line}\n{body}",
                )
            )
            idx += 1
        else:
            paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
            buf = ""
            for para in paragraphs:
                if buf and len(buf) + len(para) + 2 > max_chars:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{path.stem}_{idx:03d}",
                            source_file=path.name,
                            section_title=first_line,
                            content=f"{first_line}\n{buf}",
                        )
                    )
                    idx += 1
                    buf = para
                else:
                    buf = f"{buf}\n\n{para}" if buf else para
            if buf:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.stem}_{idx:03d}",
                        source_file=path.name,
                        section_title=first_line,
                        content=f"{first_line}\n{buf}",
                    )
                )
                idx += 1

    return chunks


class RetentionRAGAssistant:
    """End-to-end RAG knowledge assistant over ChurnMonk's retention playbooks."""

    def __init__(
        self,
        config: AppConfig | None = None,
        index_path: Path | None = None,
        llm_client: LLMClient | None = None,
        min_relevance_score: float = 0.08,
    ) -> None:
        self.cfg = config or get_config()
        self.index_path = (
            index_path or (self.cfg.paths.artifacts_dir / "rag_index.joblib")
        ).resolve()
        self.llm = llm_client or LLMClient(config=self.cfg)
        self.min_relevance_score = min_relevance_score

        self.vectorizer: TfidfVectorizer | None = None
        self.embeddings: np.ndarray | None = None
        self.chunks: list[DocumentChunk] = []

    def build_index(self, kb_dir: Path | None = None) -> dict[str, Any]:
        """Ingest all Markdown files from knowledge_base/, embed, and persist vector index."""
        target_dir = (kb_dir or self.cfg.paths.knowledge_base_dir).resolve()
        if not target_dir.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {target_dir}")

        md_files = sorted(target_dir.glob("*.md"))
        if not md_files:
            raise FileNotFoundError(f"No .md documents found in {target_dir}")

        all_chunks: list[DocumentChunk] = []
        for md_path in md_files:
            all_chunks.extend(chunk_markdown_document(md_path))

        corpus = [f"{c.source_file} {c.section_title} {c.content}" for c in all_chunks]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            norm="l2",
        )
        mat = vectorizer.fit_transform(corpus).toarray().astype(np.float32)

        self.vectorizer = vectorizer
        self.embeddings = mat
        self.chunks = all_chunks

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": vectorizer,
                "embeddings": mat,
                "chunks": [c.model_dump() for c in all_chunks],
            },
            self.index_path,
        )
        logger.info(
            "Built RAG index | docs=%s | chunks=%s | dims=%s -> %s",
            len(md_files),
            len(all_chunks),
            mat.shape[1],
            self.index_path,
        )
        return {
            "documents_indexed": [p.name for p in md_files],
            "n_chunks": len(all_chunks),
            "embedding_dims": int(mat.shape[1]),
            "index_path": str(self.index_path),
        }

    def load_index(self) -> None:
        """Load persisted vector index from disk (auto-builds if missing)."""
        if not self.index_path.exists():
            self.build_index()
            return
        payload = joblib.load(self.index_path)
        self.vectorizer = payload["vectorizer"]
        self.embeddings = payload["embeddings"]
        self.chunks = [DocumentChunk(**c) for c in payload["chunks"]]

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return top-K semantically similar chunks using L2-normalized cosine similarity."""
        if self.vectorizer is None or self.embeddings is None:
            self.load_index()
        assert self.vectorizer is not None and self.embeddings is not None

        q_vec = self.vectorizer.transform([query]).toarray().astype(np.float32)[0]
        scores = self.embeddings @ q_vec
        top_idxs = np.argsort(-scores)[:top_k]

        results: list[RetrievedChunk] = []
        for idx in top_idxs:
            sc = float(scores[int(idx)])
            if sc >= self.min_relevance_score:
                c = self.chunks[int(idx)]
                results.append(
                    RetrievedChunk(
                        chunk_id=c.chunk_id,
                        source_file=c.source_file,
                        section_title=c.section_title,
                        content=c.content,
                        score=round(sc, 4),
                    )
                )
        return results

    @staticmethod
    def _build_extractive_fallback(question: str, retrieved: list[RetrievedChunk]) -> str:
        """Deterministic source-grounded JSON response when no live LLM key is configured."""
        if not retrieved:
            return json.dumps(
                {
                    "answer": (
                        "The ChurnMonk retention knowledge base does not contain sufficient "
                        "documentation to answer this question."
                    ),
                    "cited_sources": [],
                    "confidence": "out_of_scope",
                }
            )

        citations = [f"{r.source_file} :: {r.section_title}" for r in retrieved]
        parts: list[str] = []
        for r in retrieved[:2]:
            lines = r.content.splitlines()
            snippet = lines[1] if len(lines) > 1 else r.content
            parts.append(f"[{r.source_file} :: {r.section_title}] {snippet}")

        answer_text = " ".join(parts)
        top_score = retrieved[0].score
        conf = "high" if top_score >= 0.25 else "medium"
        return json.dumps(
            {
                "answer": answer_text,
                "cited_sources": citations,
                "confidence": conf,
            }
        )

    def answer(self, question: str, top_k: int = 3) -> RAGAnswer:
        """Retrieve relevant knowledge-base chunks and generate a grounded, cited answer."""
        retrieved = self.retrieve(question, top_k=top_k)

        if not retrieved:
            return RAGAnswer(
                question=question,
                answer=(
                    "The ChurnMonk retention knowledge base does not contain documentation "
                    "relevant to this question. Try asking about retention interventions, "
                    "churn/CLV metric definitions, uplift vs. risk, or discount governance."
                ),
                cited_sources=[],
                confidence="out_of_scope",
                retrieved_chunks=[],
                is_grounded=True,
                prompt_version=RAG_PROMPT_VERSION,
                provider="guardrail",
                latency_ms=0.0,
                estimated_cost_usd=0.0,
            )

        context_blocks = "\n\n---\n\n".join(
            f"SOURCE: {r.source_file} :: {r.section_title}\n{r.content}" for r in retrieved
        )
        user_prompt = f"QUESTION:\n{question}\n\nKNOWLEDGE BASE EXCERPTS:\n{context_blocks}"
        fallback_json = self._build_extractive_fallback(question, retrieved)

        llm_resp = self.llm.generate(
            system_prompt=_RAG_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            prompt_version=RAG_PROMPT_VERSION,
            task_name="rag_knowledge_assistant",
            fallback_text=fallback_json,
            json_mode=True,
        )

        try:
            parsed = json.loads(llm_resp.text)
            ans_text = str(parsed["answer"])
            cited = [str(s) for s in parsed.get("cited_sources", [])]
            conf = str(parsed.get("confidence", "medium"))
        except Exception:
            parsed = json.loads(fallback_json)
            ans_text = str(parsed["answer"])
            cited = [str(s) for s in parsed["cited_sources"]]
            conf = str(parsed["confidence"])

        valid_sources = {f"{r.source_file} :: {r.section_title}" for r in retrieved}
        valid_files = {r.source_file for r in retrieved}
        grounded = bool(cited) and all(
            (c in valid_sources) or any(f in c for f in valid_files) for c in cited
        )

        return RAGAnswer(
            question=question,
            answer=ans_text,
            cited_sources=cited,
            confidence=conf,
            retrieved_chunks=retrieved,
            is_grounded=grounded,
            prompt_version=llm_resp.prompt_version,
            provider=llm_resp.provider,
            latency_ms=llm_resp.latency_ms,
            estimated_cost_usd=llm_resp.estimated_cost_usd,
        )
