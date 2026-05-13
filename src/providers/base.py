"""Provider interfaces for embeddings and LLM query expansion.

Defining these as Protocols (PEP 544) instead of ABCs keeps the contract
structural: any object exposing the right shape is a valid provider, no
inheritance required. This is what lets us swap a sentence-transformers
backend for a Vertex AI backend without the pipeline knowing or caring.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


@runtime_checkable
class LLMProvider(Protocol):
    def expand(self, query: str) -> str:
        ...
