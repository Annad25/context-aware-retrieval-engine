"""Unit tests for local provider implementations.

Mirrors the assessment blueprint's "Test the Mocks Independently"
guidance: before testing the orchestration pipeline, prove the
stand-in providers behave as the real Vertex SDK objects would. The
adapter-level shape tests for the SDK itself live in
test_vertex_adapter.py — this file is for the *local* providers used
in benchmark runs.

LocalEmbeddingProvider is exercised by a smoke test that asserts shape
and normalization. We don't test embedding quality at unit level —
that's what the benchmark in retrieval_benchmark.md is for.
"""
from __future__ import annotations

import math

import pytest

from src.benchmark import CASES
from src.providers.local import MockLLMProvider


# --- MockLLMProvider ---

def test_mock_llm_expands_known_query_into_longer_paraphrase():
    """The benchmark's 3 canonical queries each have a hardcoded expansion."""
    provider = MockLLMProvider()
    query = "How does the system handle peak load?"
    expanded = provider.expand(query)

    assert isinstance(expanded, str)
    assert expanded != query
    # Expansion is meaningfully longer (not just whitespace tweak).
    assert len(expanded) > 2 * len(query)


def test_mock_llm_passes_unknown_queries_through_unchanged():
    """Graceful fallback: queries not in the table aren't fabricated for."""
    provider = MockLLMProvider()
    unknown = "What is the capital of France?"
    assert provider.expand(unknown) == unknown


def test_mock_llm_accepts_custom_expansion_table():
    """Injection point for test scenarios that want non-default expansions."""
    provider = MockLLMProvider(
        expansions={"hello": "extended greeting"},
        pattern_expansions=[],
    )
    assert provider.expand("hello") == "extended greeting"
    # With pattern rules disabled, old benchmark keys are no longer expanded.
    assert provider.expand("How does the system handle peak load?") == (
        "How does the system handle peak load?"
    )


def test_mock_llm_covers_all_benchmark_queries():
    """Regression guard: benchmark cases should not silently bypass Strategy B."""
    provider = MockLLMProvider()
    for case in CASES:
        assert provider.expand(case.query) != case.query, f"missing expansion for: {case.query}"


def test_mock_llm_expands_semantically_related_paraphrase():
    provider = MockLLMProvider()
    query = "How do we limit damage from a lost laptop?"
    expanded = provider.expand(query)
    assert expanded != query
    assert "hardware-bound authentication" in expanded


# --- LocalEmbeddingProvider ---

@pytest.mark.slow
def test_local_embedder_returns_unit_normalized_384_dim_vectors(local_embedder):
    """Shape + normalization smoke test.

    Slow (~1-2s for first model load), but worth running to catch:
      - sentence-transformers API drift
      - normalize_embeddings=True regressing to False
      - model upgrade changing the dimensionality

    The real textembedding-gecko is 768-dim, so this test would need
    updating when swapping to the production provider — and we *want*
    it to fail loudly in that case so dimension assumptions in the
    rest of the codebase are revisited.
    """
    vectors = local_embedder.embed(["hello world", "another sentence"])

    assert len(vectors) == 2
    assert all(isinstance(v, list) for v in vectors)
    assert all(len(v) == 384 for v in vectors), (
        "all-MiniLM-L6-v2 outputs 384-dim vectors"
    )

    # Unit-normalized: ||v|| = 1 ± float tolerance.
    for vec in vectors:
        norm = math.sqrt(sum(x * x for x in vec))
        assert abs(norm - 1.0) < 1e-5, f"vector not normalized (norm={norm})"


def test_local_embedder_returns_empty_list_for_empty_input(local_embedder):
    assert local_embedder.embed([]) == []
