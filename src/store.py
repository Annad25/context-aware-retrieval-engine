"""Chroma-backed vector store.

Two configuration decisions worth flagging:

1. ``hnsw:space=cosine``. Chroma's default is L2 (squared Euclidean), which
   is the wrong metric for sentence-transformer embeddings - those are
   L2-normalized, so cosine and Euclidean rank identically, but cosine
   distance lands in a bounded, interpretable range. We set it explicitly.

2. ``anonymized_telemetry=False``. Chroma phones home by default. Off, so
   benchmark runs are quiet and reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import chromadb
from chromadb.config import Settings

from src.chunker import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    title: str
    text: str
    # Chroma returns *distance* (lower = closer). For cosine space the
    # value is (1 - cosine_similarity), so similarity = 1 - distance.
    distance: float

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


@runtime_checkable
class ChunkStore(Protocol):
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        ...

    def query(self, embedding: list[float], top_k: int = 3) -> list[RetrievedChunk]:
        ...


class VectorStore:
    def __init__(self, collection_name: str = "wiki", reset_collection: bool = False) -> None:
        self._collection_name = collection_name
        self._client = chromadb.EphemeralClient(
            settings=Settings(anonymized_telemetry=False)
        )
        if reset_collection:
            self.reset()
        else:
            self._collection = self._get_or_create_collection()

    def _create_collection(self):
        return self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _get_or_create_collection(self):
        try:
            return self._client.get_collection(self._collection_name)
        except Exception:
            return self._create_collection()

    def reset(self) -> None:
        self.drop(ignore_missing=True)
        self._collection = self._create_collection()

    def drop(self, ignore_missing: bool = False) -> None:
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:
            if not ignore_missing:
                raise

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunk/embedding length mismatch: {len(chunks)} vs {len(embeddings)}"
            )
        self._collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"title": c.title} for c in chunks],
            embeddings=embeddings,
        )

    def query(self, embedding: list[float], top_k: int = 3) -> list[RetrievedChunk]:
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
        )
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]
        return [
            RetrievedChunk(
                chunk_id=ids[i],
                title=metas[i]["title"],
                text=docs[i],
                distance=float(dists[i]),
            )
            for i in range(len(ids))
        ]
