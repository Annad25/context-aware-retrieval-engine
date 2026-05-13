"""Interactive CLI for testing retrieval behavior locally."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import RAGPipeline
from src.providers.local import LocalEmbeddingProvider, MockLLMProvider
from src.store import RetrievedChunk, VectorStore


REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = REPO_ROOT / "data" / "internal_architecture_wiki.md"


def _serialize_results(results: list[RetrievedChunk]) -> list[dict]:
    return [
        {
            "title": result.title,
            "similarity": round(result.similarity, 4),
            "chunk_id": result.chunk_id,
            "text": result.text,
        }
        for result in results
    ]


def build_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline(
        embedder=LocalEmbeddingProvider(),
        llm=MockLLMProvider(),
        store=VectorStore(collection_name="cli_session", reset_collection=True),
    )
    pipeline.ingest(CORPUS_PATH)
    return pipeline


def run_query(query: str, top_k: int) -> dict:
    pipeline = build_pipeline()
    expanded_query = pipeline.expand_query(query)
    raw_results = pipeline.search_raw(query, top_k=top_k)
    expanded_results = pipeline.search_expanded(
        query,
        top_k=top_k,
        expanded_query=expanded_query,
    )
    return {
        "query": query,
        "expanded_query": expanded_query,
        "strategy_a": _serialize_results(raw_results),
        "strategy_b": _serialize_results(expanded_results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local retrieval comparison for one query."
    )
    parser.add_argument("--query", required=True, help="User query to evaluate.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of results to return per strategy.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of a text summary.",
    )
    args = parser.parse_args()

    result = run_query(args.query, args.top_k)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"Query: {result['query']}")
    print(f"Expanded query: {result['expanded_query']}")
    print("")
    print("Strategy A - raw vector search")
    for index, item in enumerate(result["strategy_a"], start=1):
        print(f"{index}. {item['title']} (similarity={item['similarity']:.4f})")
    print("")
    print("Strategy B - AI-enhanced retrieval")
    for index, item in enumerate(result["strategy_b"], start=1):
        print(f"{index}. {item['title']} (similarity={item['similarity']:.4f})")


if __name__ == "__main__":
    main()
