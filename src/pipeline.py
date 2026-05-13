"""RAG pipeline orchestrator.

Receives its embedding and LLM providers via constructor injection. The
pipeline itself has no knowledge of sentence-transformers, Vertex AI, or
any concrete backend — it just calls the protocol methods. That's the
seam tests use to swap real providers for fakes.
"""
from __future__ import annotations

from pathlib import Path

from src.chunker import Chunk, chunk_markdown
from src.providers.base import EmbeddingProvider, LLMProvider
from src.store import ChunkStore, RetrievedChunk


class RAGPipeline:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        store: ChunkStore,
    ) -> None:
        self._embedder = embedder
        self._llm = llm
        self._store = store

    def ingest(self, document_path: str | Path) -> list[Chunk]:
        """Read, chunk, embed, and store a markdown document.

        Returns the chunks for callers that want to inspect what was
        ingested — the pipeline itself doesn't retain them, since the
        store is the system of record after ingestion.
        """
        text = Path(document_path).read_text(encoding="utf-8")
        chunks = chunk_markdown(text)
        embeddings = self._embedder.embed([c.text for c in chunks])
        self._store.add(chunks, embeddings)
        return chunks

    def search_raw(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Strategy A: embed the user's query directly."""
        [embedding] = self._embedder.embed([query])
        return self._store.query(embedding, top_k=top_k)

    def expand_query(self, query: str) -> str:
        return self._llm.expand(query)

    def search_expanded(
        self,
        query: str,
        top_k: int = 3,
        expanded_query: str | None = None,
    ) -> list[RetrievedChunk]:
        """Strategy B: LLM rewrites the query before embedding."""
        expanded = expanded_query if expanded_query is not None else self.expand_query(query)
        [embedding] = self._embedder.embed([expanded])
        return self._store.query(embedding, top_k=top_k)
