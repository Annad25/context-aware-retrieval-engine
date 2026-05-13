"""Make the repo root importable so tests can `from src... import ...`."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.providers.local import LocalEmbeddingProvider


@pytest.fixture(scope="session")
def local_embedder() -> LocalEmbeddingProvider:
    """Shared embedder fixture so slow tests reuse one provider instance."""
    return LocalEmbeddingProvider()
