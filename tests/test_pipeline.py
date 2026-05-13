"""Pipeline-level tests.

Two flavors of test in this file:

  - **Fast path** uses ``FakeEmbedder`` / ``FakeLLM`` injected via the
    constructor. No model downloads, no SDK, runs in milliseconds.
    The pipeline doesn't know the providers are fakes — that's the
    point of the Protocol-based interfaces.

  - **Integration path** uses the real ``LocalEmbeddingProvider`` and
    ``MockLLMProvider`` with the real corpus, asserting retrieval
    quality at the keyword level (the blueprint's
    "Assert Quality: top result contains 'NGINX'" pattern). Slower
    (~1-2s for the model load) but exercises the same code path the
    benchmark does.

No ``@patch`` in this file. Mocking the Vertex SDK at the import level
is verified separately in test_vertex_adapter.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.pipeline import RAGPipeline
from src.benchmark import CASES
from src.providers.local import MockLLMProvider
from src.store import VectorStore


REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "data" / "internal_architecture_wiki.md"


class FakeEmbedder:
    """Hash-based pseudo-embedder: deterministic, no model download.

    Each text is mapped to a sparse 8-dim vector keyed off the words it
    contains. Texts that share vocabulary share direction, which is all
    we need to test the pipeline plumbing — we are *not* testing
    embedding quality here.
    """

    _VOCAB = [
        "load", "traffic", "scaling", "compromised",
        "credential", "telemetry", "asynchronous", "kafka",
    ]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [1.0 if word in lowered else 0.0 for word in self._VOCAB]
            # Normalize so cosine math is well-behaved.
            norm = sum(v * v for v in vec) ** 0.5
            if norm == 0:
                # Avoid all-zeros vectors; fall back to a fixed direction.
                vec = [1.0] + [0.0] * (len(self._VOCAB) - 1)
                norm = 1.0
            out.append([v / norm for v in vec])
        return out


class FakeLLM:
    """LLM stand-in that injects the corpus's vocabulary into the query."""

    _EXPANSIONS = {
        "peak load": "peak load traffic scaling",
        "laptop stolen": "compromised credential",
        "audit logs sync": "telemetry asynchronous kafka",
    }

    def expand(self, query: str) -> str:
        return self._EXPANSIONS.get(query, query)


@pytest.fixture
def ingested() -> tuple[RAGPipeline, list]:
    """A pipeline that has ingested the corpus, plus the chunk list.

    Function-scoped (pytest's default), so each test gets a fresh
    VectorStore. The ``yield``+cleanup form is explicit about the
    isolation contract even though Python would GC the store either
    way — being visibly disciplined here matters more than the
    functional difference, because the next maintainer can't tell at
    a glance that ``return`` would be safe.

    Returning ``(pipeline, chunks)`` instead of just the pipeline lets
    tests inspect what was ingested via the public return value rather
    than reaching into pipeline internals.
    """
    store = VectorStore(collection_name="pipeline_test", reset_collection=True)
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
        store=store,
    )
    chunks = pipeline.ingest(CORPUS)
    yield pipeline, chunks
    # Explicit teardown: drop the collection so process-shared Chroma
    # state doesn't leak between tests.
    store.drop(ignore_missing=True)


def test_ingest_loads_all_six_sections(ingested):
    _, chunks = ingested
    assert len(chunks) == 6


def test_strategy_a_returns_top_k_results(ingested):
    pipeline, _ = ingested
    results = pipeline.search_raw("peak load", top_k=3)
    assert len(results) == 3
    # Results carry both chunk text and metric scores.
    assert all(r.text for r in results)
    assert all(0.0 <= r.similarity <= 1.0 for r in results)


def test_strategy_b_expands_then_retrieves(ingested):
    # With FakeLLM, "peak load" -> "peak load traffic scaling".
    # The chunk titled "Managing Traffic and High Availability" contains
    # both "traffic" and "scaling" → it should rank #1 after expansion
    # but is unlikely to under raw search where the query is just "load".
    pipeline, _ = ingested
    results_a = pipeline.search_raw("peak load", top_k=3)
    results_b = pipeline.search_expanded("peak load", top_k=3)

    target = "Managing Traffic and High Availability"
    ranks_a = [r.title for r in results_a]
    ranks_b = [r.title for r in results_b]

    # Strategy B should rank the target at #1.
    assert ranks_b[0] == target
    # And we expect at least as good a ranking as Strategy A.
    rank_a = ranks_a.index(target) + 1 if target in ranks_a else 99
    rank_b = ranks_b.index(target) + 1 if target in ranks_b else 99
    assert rank_b <= rank_a


def test_pipeline_calls_expand_on_injected_llm():
    """The pipeline routes Strategy B queries through the LLM provider.

    Uses its own pipeline (not the shared fixture) because it swaps in a
    recording LLM to verify the call happened.
    """
    captured: list[str] = []

    class RecordingLLM:
        def expand(self, query: str) -> str:
            captured.append(query)
            return query

    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        llm=RecordingLLM(),
        store=VectorStore(collection_name="recording_test", reset_collection=True),
    )
    pipeline.ingest(CORPUS)
    pipeline.search_expanded("anything", top_k=1)
    assert captured == ["anything"]


# --- Integration tests with REAL providers ---
# These exercise the exact code path the benchmark uses. Slow (~1-2s)
# due to sentence-transformers model load, but assert retrieval quality
# at the keyword level — the blueprint's "Assert Quality" pattern.


@pytest.fixture
def real_pipeline(local_embedder) -> RAGPipeline:
    """Real LocalEmbeddingProvider + MockLLMProvider, real corpus.

    Separate from the ``ingested`` fixture because:
      - Model load shouldn't run for tests that don't need it.
      - Different collection name keeps state isolated.
    """
    store = VectorStore(collection_name="integration_test", reset_collection=True)
    pipeline = RAGPipeline(
        embedder=local_embedder,
        llm=MockLLMProvider(),
        store=store,
    )
    pipeline.ingest(CORPUS)
    yield pipeline
    store.drop(ignore_missing=True)


@pytest.mark.slow
def test_integration_strategy_a_returns_traffic_chunk_for_peak_load_query(
    real_pipeline: RAGPipeline,
):
    """Strategy A with the real embedder finds the traffic/HA chunk
    and the chunk text contains the expected keyword (NGINX).

    This is the blueprint's 'Assert Quality' check: not just "3 results
    returned" but "the right content is in the top result."
    """
    results = real_pipeline.search_raw(
        "How does the system handle peak load?", top_k=3
    )

    assert len(results) == 3
    assert results[0].title == "Managing Traffic and High Availability"
    # The target chunk's body mentions NGINX and autoscaling — both
    # should appear in the top result's text.
    assert "NGINX" in results[0].text
    assert "autoscaling" in results[0].text.lower()


@pytest.mark.slow
def test_integration_strategy_b_outperforms_a_on_confidence(
    real_pipeline: RAGPipeline,
):
    """End-to-end check that the benchmark's headline result holds:
    Strategy B retrieves the target chunk at strictly higher similarity
    than Strategy A.

    Uses the stolen-laptop query because it has the largest A→B lift
    in the benchmark (0.28 → 0.55) — most robust to small numerical
    perturbations.
    """
    query = "What happens if a developer's laptop gets stolen?"
    target = "Identity and Zero-Trust Security"

    results_a = real_pipeline.search_raw(query, top_k=3)
    results_b = real_pipeline.search_expanded(query, top_k=3)

    # Both strategies find the target.
    assert results_a[0].title == target
    assert results_b[0].title == target

    # Strategy B's similarity is higher (the actual benchmark headline).
    assert results_b[0].similarity > results_a[0].similarity


def test_benchmark_cases_cover_more_than_minimum_queries():
    assert len(CASES) >= 5
