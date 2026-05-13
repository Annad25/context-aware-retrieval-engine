"""Bootstrap helper for the local embedding model.

Use this once on a clean machine if you want the benchmark and slow tests to
run without performing an implicit model download during the first query.
"""
from __future__ import annotations

from src.providers.local import warm_up_local_model


def main() -> None:
    warm_up_local_model()
    print("Local embedding model is available in cache.")


if __name__ == "__main__":
    main()
