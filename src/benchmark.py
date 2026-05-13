"""Benchmark runner: executes the 3 assessment queries under both
strategies and writes a comparison report.

This file is the *measurement* half of the benchmark: it runs queries
and computes metrics. The *presentation* half (markdown rendering, prose,
caveat blocks) lives in src/report.py. Keeping them apart means editing
the report narrative doesn't require touching benchmark logic, and vice
versa.

The "target chunk" for each query is what a domain expert would say is
the correct answer. We use it to compute rank-based metrics; we do not
feed it into the retrieval pipeline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.pipeline import RAGPipeline
from src.providers.local import LocalEmbeddingProvider, MockLLMProvider
from src.report import render_markdown
from src.store import RetrievedChunk, VectorStore


REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = REPO_ROOT / "data" / "internal_architecture_wiki.md"
REPORT_PATH = REPO_ROOT / "retrieval_benchmark.md"
JSON_REPORT_PATH = REPO_ROOT / "retrieval_benchmark.json"


@dataclass
class BenchmarkCase:
    query: str
    target_chunk_title: str


CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        query="How does the system handle peak load?",
        target_chunk_title="Managing Traffic and High Availability",
    ),
    BenchmarkCase(
        query="What happens if a developer's laptop gets stolen?",
        target_chunk_title="Identity and Zero-Trust Security",
    ),
    BenchmarkCase(
        query="Are audit logs written synchronously or asynchronously?",
        target_chunk_title="Observability and Event Telemetry",
    ),
    BenchmarkCase(
        query="How do you stop a bad release from hitting every user at once?",
        target_chunk_title="Deployment and CI/CD Methodology",
    ),
    BenchmarkCase(
        query="How are repeated reads kept off the primary database?",
        target_chunk_title="State Management and Caching",
    ),
]


def _rank_of(target_title: str, results: list[RetrievedChunk]) -> int | None:
    """1-indexed rank of the target chunk, or None if not in results."""
    for i, r in enumerate(results, start=1):
        if r.title == target_title:
            return i
    return None


def _serialize_results(results: list[RetrievedChunk]) -> list[dict]:
    return [
        {"title": r.title, "similarity": round(r.similarity, 4)}
        for r in results
    ]


def _reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank is not None else 0.0


def _build_case_report(
    case: BenchmarkCase,
    expanded_query: str,
    results_a: list[RetrievedChunk],
    results_b: list[RetrievedChunk],
) -> dict:
    rank_a = _rank_of(case.target_chunk_title, results_a)
    rank_b = _rank_of(case.target_chunk_title, results_b)
    sim_a = results_a[rank_a - 1].similarity if rank_a else None
    sim_b = results_b[rank_b - 1].similarity if rank_b else None
    delta = (sim_b - sim_a) if (sim_a is not None and sim_b is not None) else None

    return {
        "query": case.query,
        "target_chunk_title": case.target_chunk_title,
        "expanded_query": expanded_query,
        "strategy_a": {
            "results": _serialize_results(results_a),
            "target_rank": rank_a,
            "target_similarity": round(sim_a, 4) if sim_a is not None else None,
        },
        "strategy_b": {
            "results": _serialize_results(results_b),
            "target_rank": rank_b,
            "target_similarity": round(sim_b, 4) if sim_b is not None else None,
        },
        "confidence_delta": round(delta, 4) if delta is not None else None,
    }


def run_benchmark() -> dict:
    # Keep a local reference to the LLM so the report can log the
    # expanded query string without reaching into pipeline internals.
    llm = MockLLMProvider()
    pipeline = RAGPipeline(
        embedder=LocalEmbeddingProvider(),
        llm=llm,
        store=VectorStore(collection_name="benchmark", reset_collection=True),
    )
    pipeline.ingest(CORPUS_PATH)

    cases_output: list[dict] = []
    hits_a_at_1 = hits_b_at_1 = 0
    hits_a_at_3 = hits_b_at_3 = 0
    rr_a_total = rr_b_total = 0.0
    deltas: list[float] = []

    for case in CASES:
        expanded_query = pipeline.expand_query(case.query)
        results_a = pipeline.search_raw(case.query, top_k=3)
        results_b = pipeline.search_expanded(
            case.query,
            top_k=3,
            expanded_query=expanded_query,
        )

        case_report = _build_case_report(
            case=case,
            expanded_query=expanded_query,
            results_a=results_a,
            results_b=results_b,
        )
        cases_output.append(case_report)

        rank_a = case_report["strategy_a"]["target_rank"]
        rank_b = case_report["strategy_b"]["target_rank"]
        if rank_a == 1:
            hits_a_at_1 += 1
        if rank_b == 1:
            hits_b_at_1 += 1
        if rank_a is not None:
            hits_a_at_3 += 1
        if rank_b is not None:
            hits_b_at_3 += 1
        rr_a_total += _reciprocal_rank(rank_a)
        rr_b_total += _reciprocal_rank(rank_b)
        if case_report["confidence_delta"] is not None:
            deltas.append(case_report["confidence_delta"])

    summary = {
        "queries": len(CASES),
        "strategy_a": {"hit_at_1": hits_a_at_1, "hit_at_3": hits_a_at_3},
        "strategy_b": {"hit_at_1": hits_b_at_1, "hit_at_3": hits_b_at_3},
        "mrr": {
            "strategy_a": round(rr_a_total / len(CASES), 4),
            "strategy_b": round(rr_b_total / len(CASES), 4),
        },
        "mean_confidence_delta": (
            round(sum(deltas) / len(deltas), 4) if deltas else None
        ),
    }
    return {"summary": summary, "cases": cases_output}


def main() -> None:
    report = run_benchmark()
    REPORT_PATH.write_text(render_markdown(report), encoding="utf-8")
    JSON_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {JSON_REPORT_PATH}")


if __name__ == "__main__":
    main()
