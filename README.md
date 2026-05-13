# Context-Aware Retrieval Engine

This repository implements the assessment as a local semantic retrieval pipeline over a small technical corpus.

It covers the required pieces:

- local document ingestion and chunking
- local embeddings
- local vector search
- two retrieval strategies
  - **Strategy A:** raw vector search
  - **Strategy B:** query expansion before vector search
- benchmark output in Markdown and JSON
- mocked Vertex-style provider adapters and tests

## What was built

The pipeline ingests the Markdown corpus in [internal_architecture_wiki.md](Rag_Assessment/data/internal_architecture_wiki.md:1), splits it into section-level chunks, embeds those chunks, stores them in Chroma, and retrieves the top matches for a query.

Two retrieval paths are benchmarked:

1. **Strategy A - Raw Vector Search**  
   The user query is embedded directly and searched against the vector store.

2. **Strategy B - AI-Enhanced Retrieval**  
   A mocked query expansion layer rewrites the query into a denser retrieval-oriented form before embedding and search.

The benchmark compares both strategies on labeled queries and writes:

- [retrieval_benchmark.md](Rag_Assessment/retrieval_benchmark.md:1)
- [retrieval_benchmark.json](Rag_Assessment/retrieval_benchmark.json:1)

## Repository structure

```text
Rag_Assessment/
|- data/
|  `- internal_architecture_wiki.md
|- src/
|  |- benchmark.py
|  |- bootstrap.py
|  |- chunker.py
|  |- cli.py
|  |- pipeline.py
|  |- report.py
|  |- store.py
|  `- providers/
|     |- base.py
|     |- local.py
|     `- vertex.py
|- tests/
|- retrieval_benchmark.md
|- retrieval_benchmark.json
`- requirements.txt
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Bootstrap the local embedding model once on a clean machine:

```bash
python -m src.bootstrap
```

That step downloads the local sentence-transformers model into cache. After that, benchmark and test reruns are local.

## How to run

Run the benchmark:

```bash
python -m src.benchmark
```

Try one query manually:

```bash
python -m src.cli --query "How does the system handle peak load?"
```

Optional JSON output:

```bash
python -m src.cli --query "How does the system handle peak load?" --json
```

Run all tests:

```bash
python -m pytest tests -q
```

Run only fast tests:

```bash
python -m pytest tests -m "not slow" -q
```

Run model-backed tests:

```bash
python -m pytest tests -m slow -q
```

## Design walkthrough

### 1. Chunking

The corpus is already structured into small Markdown sections. For that reason, chunking is intentionally simple: one chunk per H2 section.

This keeps the implementation easy to inspect and fits the size and structure of the provided dataset.

### 2. Embeddings

The local embedding provider uses `all-MiniLM-L6-v2` from `sentence-transformers`.

This is used only as a local stand-in for the assessment. It is not intended to claim numeric equivalence with Vertex embeddings in production.

### 3. Vector store

Chroma is used as the local vector database. The store is wrapped behind a simple interface so the retrieval pipeline does not depend directly on a production backend.

### 4. Query expansion

The expansion layer is mocked locally through `MockLLMProvider`.

It is deterministic and rule-based. That keeps the benchmark reproducible while still showing the effect of Strategy B on retrieval.

### 5. Orchestration

`RAGPipeline` is the main orchestrator. It handles:

- document ingestion
- chunk embedding
- vector store writes
- raw retrieval
- expanded-query retrieval

The pipeline depends on abstract provider/store contracts rather than hardcoded concrete implementations. That is the main boundary that makes the code easy to test and easy to migrate.

## Benchmark and evaluation

The benchmark currently evaluates 5 labeled queries against the provided corpus.

It reports:

- `Hit@1`
- `Hit@3`
- `MRR`
- mean similarity lift on the target chunk for Strategy B over Strategy A

Because the corpus is small, both strategies often retrieve the correct chunk at rank 1. In this setup, the more useful comparison signal is not only rank, but also whether Strategy B increases similarity and improves separation from nearby distractors.

This benchmark is therefore useful for demonstrating retrieval behavior, but it should not be presented as production-scale statistical proof.

## Similarity metric: Cosine vs. Euclidean

The local vector store is configured for cosine space.

Why cosine was chosen:

1. The local sentence embeddings are normalized, so cosine is a natural semantic similarity measure.
2. Cosine scores are easier to interpret consistently than Euclidean distances.
3. Cosine is a stronger default for semantic retrieval because it emphasizes vector direction rather than raw magnitude.

Why not Euclidean:

1. Euclidean distance is less interpretable across embedding models and corpora.
2. It becomes less robust when vector magnitude varies.
3. For semantic retrieval, directional similarity is usually the more relevant signal.

For this assessment, cosine is the better fit mathematically and operationally.

## Migration to Vertex AI Vector Search (Matching Engine)

The local implementation is intentionally structured so that production migration is an adapter change, not a pipeline rewrite.

### What stays the same

The retrieval flow remains the same:

1. ingest documents
2. chunk them
3. generate embeddings
4. store vectors
5. retrieve nearest neighbors for a query embedding

### What changes

#### Embedding provider

`LocalEmbeddingProvider` would be replaced with a production provider that calls Vertex embeddings.

#### Query expansion provider

`MockLLMProvider` would be replaced with a real expansion model, or removed if later evaluation shows reranking or hybrid retrieval is a better production choice.

#### Vector store backend

The local Chroma store would be replaced by a `MatchingEngineStore` implementing the same store contract.

That production adapter would map:

- `add(chunks, embeddings)` -> batched datapoint upserts
- `query(embedding, top_k)` -> nearest-neighbor search on the deployed index endpoint

### Production design for Matching Engine

In production, the migration would look like this:

1. Create a Vertex AI Vector Search index using the embedding dimension required by the production embedding model.
2. Use a distance configuration that matches normalized embedding retrieval. Operationally, this is commonly modeled with dot-product style search on normalized vectors, which aligns with cosine-style ranking behavior.
3. Deploy the index to an index endpoint sized for expected traffic.
4. Batch vector upserts during ingestion or re-indexing.
5. Query the endpoint with the query embedding and `top_k` nearest-neighbor retrieval.

### Operational points to account for

A real migration also requires:

1. service account authentication and correct `aiplatform` permissions
2. explicit indexing/upsert workflows instead of assuming local immediate writes
3. batching and caching to control latency and cost
4. metadata support for future filtering
5. retrieval observability and broader offline evaluation

The key point is that the current code already isolates the provider and store boundaries, so migrating to Vertex AI Vector Search is a contained implementation change.

## Testing

The test suite covers:

- chunking behavior
- local provider behavior
- vector store behavior
- pipeline retrieval logic
- mocked Vertex adapter behavior

Run the suite with:

```bash
python -m pytest tests -q
```

## Assessment requirement mapping

This repository covers the required deliverables:

- **Source code:** modular files for embedding, storage, retrieval, benchmarking, and reporting
- **Tests:** pytest coverage for the retrieval pipeline and mocked Vertex SDK adapters
- **Benchmark evidence:** generated Markdown and JSON comparison artifacts
- **Documentation:** explicit explanation of cosine vs. Euclidean similarity and a concrete production migration path to Vertex AI Vector Search (Matching Engine)
