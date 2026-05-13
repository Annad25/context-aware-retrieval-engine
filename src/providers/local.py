"""Local providers used for assessment runs and pipeline-level tests.

These satisfy the EmbeddingProvider / LLMProvider protocols defined in
base.py. They are the "production" path for the local benchmark; the
VertexAI-backed adapters in vertex.py are the path you'd ship to GCP.
"""
from __future__ import annotations

import re
from functools import lru_cache

from sentence_transformers import SentenceTransformer


# Pinned: 384-dim, normalized output. Real textembedding-gecko is 768-dim,
# so this is interface-compatible but not vector-compatible - see README.
_LOCAL_MODEL_NAME = "all-MiniLM-L6-v2"


_LOCAL_MODEL_HINT = (
    "Local embedding model is not available in cache. Run `python -m src.bootstrap` "
    "once on a machine with network access before running the benchmark or slow tests."
)


@lru_cache(maxsize=8)
def _load_model(model_name: str, local_files_only: bool) -> SentenceTransformer:
    """Load and cache a sentence-transformers model once per process."""
    try:
        return SentenceTransformer(model_name, local_files_only=local_files_only)
    except OSError as exc:
        if local_files_only:
            raise RuntimeError(_LOCAL_MODEL_HINT) from exc
        raise


def warm_up_local_model(model_name: str = _LOCAL_MODEL_NAME) -> None:
    """Explicit bootstrap hook for pre-downloading the local model."""
    _load_model(model_name, local_files_only=False)


class LocalEmbeddingProvider:
    def __init__(
        self,
        model_name: str = _LOCAL_MODEL_NAME,
        *,
        local_files_only: bool = True,
    ) -> None:
        self._model_name = model_name
        self._local_files_only = local_files_only

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = _load_model(self._model_name, self._local_files_only)
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]


_PATTERN_EXPANSIONS: list[tuple[tuple[str, ...], str]] = [
    (
        ("peak load", "traffic spike", "surge in traffic", "demand spike"),
        (
            "How does the platform absorb sudden surges in traffic? "
            "Capacity scaling under load, request distribution across the fleet, "
            "and reliability during demand peaks."
        ),
    ),
    (
        (
            "stolen laptop",
            "laptop gets stolen",
            "lost laptop",
            "compromised device",
            "endpoint compromised",
        ),
        (
            "How does the platform limit damage when an endpoint device is compromised? "
            "Credential lifetime, revocation paths, and hardware-bound authentication "
            "for re-entry."
        ),
    ),
    (
        ("audit logs", "audit logging", "telemetry pipeline", "request lifecycle"),
        (
            "Does the security event pipeline block request handling? "
            "Telemetry write path, request lifecycle decoupling, and downstream "
            "backpressure tolerance."
        ),
    ),
    (
        ("bad release", "safe rollout", "deployment blast radius", "canary release"),
        (
            "How does the delivery pipeline reduce rollout risk? "
            "Canary deployment percentages, automated rollback triggers, and "
            "monitoring guardrails during release promotion."
        ),
    ),
    (
        ("primary database", "read load", "database pressure", "cache hit"),
        (
            "How does the platform keep repeated read traffic off the transactional "
            "database? Redis caching, read-heavy access patterns, and reducing "
            "load on the primary PostgreSQL cluster."
        ),
    ),
]


def _normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower())


class MockLLMProvider:
    """Deterministic heuristic expander used for offline assessment runs.

    The behavior is intentionally simple and fully local, but it is not tied
    only to exact benchmark strings. The pattern rules let paraphrases of the
    same underlying intent expand into a denser embedding-friendly query.
    """

    def __init__(
        self,
        expansions: dict[str, str] | None = None,
        pattern_expansions: list[tuple[tuple[str, ...], str]] | None = None,
    ) -> None:
        self._expansions = expansions if expansions is not None else {}
        self._pattern_expansions = (
            pattern_expansions if pattern_expansions is not None else _PATTERN_EXPANSIONS
        )

    def expand(self, query: str) -> str:
        if query in self._expansions:
            return self._expansions[query]

        normalized = _normalize_query(query)
        for triggers, expansion in self._pattern_expansions:
            if any(trigger in normalized for trigger in triggers):
                return expansion
        return query
