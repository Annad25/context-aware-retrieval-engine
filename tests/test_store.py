"""Store tests verify that:
1. The collection is configured for cosine space (not Chroma's L2 default).
2. add() round-trips chunks and embeddings.
3. query() returns nearest-neighbor results ordered by similarity.

We use deterministic, hand-crafted 2-D vectors so the test doesn't depend
on the sentence-transformers model — that's the LocalEmbeddingProvider's
job, not the store's.
"""
from src.chunker import Chunk
from src.store import VectorStore


def _unit(x: float, y: float) -> list[float]:
    norm = (x * x + y * y) ** 0.5
    return [x / norm, y / norm]


def test_store_is_configured_for_cosine_space():
    store = VectorStore(collection_name="metric_check", reset_collection=True)
    metadata = store._collection.metadata
    assert metadata is not None
    assert metadata.get("hnsw:space") == "cosine"


def test_query_returns_chunks_ordered_by_similarity():
    store = VectorStore(collection_name="ordering_check", reset_collection=True)
    chunks = [
        Chunk(chunk_id="a", title="A", text="aaa"),
        Chunk(chunk_id="b", title="B", text="bbb"),
        Chunk(chunk_id="c", title="C", text="ccc"),
    ]
    # Three unit vectors at known angles. The query lines up exactly with A.
    embeddings = [_unit(1, 0), _unit(0.6, 0.8), _unit(0, 1)]
    store.add(chunks, embeddings)

    results = store.query(_unit(1, 0), top_k=3)
    assert [r.chunk_id for r in results] == ["a", "b", "c"]
    assert results[0].similarity > results[1].similarity > results[2].similarity


def test_similarity_is_one_minus_distance():
    store = VectorStore(collection_name="similarity_math", reset_collection=True)
    chunks = [Chunk(chunk_id="x", title="X", text="x")]
    store.add(chunks, [_unit(1, 0)])

    results = store.query(_unit(1, 0), top_k=1)
    # Exact-match query against a unit vector: cosine distance ~ 0,
    # similarity ~ 1.
    assert results[0].similarity > 0.999
    assert abs(results[0].similarity - (1.0 - results[0].distance)) < 1e-9


def test_add_rejects_length_mismatch():
    import pytest

    store = VectorStore(collection_name="mismatch", reset_collection=True)
    chunks = [Chunk(chunk_id="a", title="A", text="a")]
    embeddings = [_unit(1, 0), _unit(0, 1)]
    with pytest.raises(ValueError, match="length mismatch"):
        store.add(chunks, embeddings)
