# Retrieval Benchmark: Strategy A vs Strategy B

This report compares two retrieval strategies over the provided local technical corpus. Strategy A embeds the user query directly. Strategy B first routes the query through a deterministic mocked expander (`MockLLMProvider`) and then embeds the expanded query.

## Summary

| Metric | Strategy A | Strategy B |
|---|---|---|
| Hit@1 | 5 / 5 | 5 / 5 |
| Hit@3 | 5 / 5 | 5 / 5 |
| MRR | 1.0000 | 1.0000 |
| Mean target similarity lift | - | **+0.1931** |

> This benchmark is intentionally small and assessment-oriented. It shows how the two retrieval paths behave on the provided corpus, but it is not evidence of production-scale statistical significance. Because the corpus is small, rank metrics saturate quickly; the more useful signal here is similarity separation and stable target ranking under query rewriting.

## Per-query results

### Query 1: How does the system handle peak load?

**Target chunk:** Managing Traffic and High Availability

**Expanded query (Strategy B):** How does the platform absorb sudden surges in traffic? Capacity scaling under load, request distribution across the fleet, and reliability during demand peaks.

**Strategy A - raw vector search:**
  1. Managing Traffic and High Availability (similarity=0.4237) <- target
  2. State Management and Caching (similarity=0.2822)
  3. Deployment and CI/CD Methodology (similarity=0.2272)
  - **Target rank:** 1

**Strategy B - AI-enhanced retrieval:**
  1. Managing Traffic and High Availability (similarity=0.4338) <- target
  2. Deployment and CI/CD Methodology (similarity=0.2574)
  3. Observability and Event Telemetry (similarity=0.2525)
  - **Target rank:** 1
  - **Target similarity delta (B - A):** up **+0.0101**

### Query 2: What happens if a developer's laptop gets stolen?

**Target chunk:** Identity and Zero-Trust Security

**Expanded query (Strategy B):** How does the platform limit damage when an endpoint device is compromised? Credential lifetime, revocation paths, and hardware-bound authentication for re-entry.

**Strategy A - raw vector search:**
  1. Identity and Zero-Trust Security (similarity=0.2772) <- target
  2. Observability and Event Telemetry (similarity=0.0541)
  3. Deployment and CI/CD Methodology (similarity=0.0250)
  - **Target rank:** 1

**Strategy B - AI-enhanced retrieval:**
  1. Identity and Zero-Trust Security (similarity=0.5478) <- target
  2. Observability and Event Telemetry (similarity=0.2591)
  3. System Architecture Overview (similarity=0.2121)
  - **Target rank:** 1
  - **Target similarity delta (B - A):** up **+0.2706**

### Query 3: Are audit logs written synchronously or asynchronously?

**Target chunk:** Observability and Event Telemetry

**Expanded query (Strategy B):** Does the security event pipeline block request handling? Telemetry write path, request lifecycle decoupling, and downstream backpressure tolerance.

**Strategy A - raw vector search:**
  1. Observability and Event Telemetry (similarity=0.5099) <- target
  2. State Management and Caching (similarity=0.1780)
  3. Deployment and CI/CD Methodology (similarity=0.1145)
  - **Target rank:** 1

**Strategy B - AI-enhanced retrieval:**
  1. Observability and Event Telemetry (similarity=0.5979) <- target
  2. Deployment and CI/CD Methodology (similarity=0.2958)
  3. State Management and Caching (similarity=0.2597)
  - **Target rank:** 1
  - **Target similarity delta (B - A):** up **+0.0879**

### Query 4: How do you stop a bad release from hitting every user at once?

**Target chunk:** Deployment and CI/CD Methodology

**Expanded query (Strategy B):** How does the delivery pipeline reduce rollout risk? Canary deployment percentages, automated rollback triggers, and monitoring guardrails during release promotion.

**Strategy A - raw vector search:**
  1. Deployment and CI/CD Methodology (similarity=0.2448) <- target
  2. Identity and Zero-Trust Security (similarity=0.1926)
  3. State Management and Caching (similarity=0.1873)
  - **Target rank:** 1

**Strategy B - AI-enhanced retrieval:**
  1. Deployment and CI/CD Methodology (similarity=0.5295) <- target
  2. Observability and Event Telemetry (similarity=0.2900)
  3. Managing Traffic and High Availability (similarity=0.2880)
  - **Target rank:** 1
  - **Target similarity delta (B - A):** up **+0.2848**

### Query 5: How are repeated reads kept off the primary database?

**Target chunk:** State Management and Caching

**Expanded query (Strategy B):** How does the platform keep repeated read traffic off the transactional database? Redis caching, read-heavy access patterns, and reducing load on the primary PostgreSQL cluster.

**Strategy A - raw vector search:**
  1. State Management and Caching (similarity=0.4444) <- target
  2. Observability and Event Telemetry (similarity=0.1415)
  3. Managing Traffic and High Availability (similarity=0.1107)
  - **Target rank:** 1

**Strategy B - AI-enhanced retrieval:**
  1. State Management and Caching (similarity=0.7566) <- target
  2. Managing Traffic and High Availability (similarity=0.3293)
  3. Observability and Event Telemetry (similarity=0.3139)
  - **Target rank:** 1
  - **Target similarity delta (B - A):** up **+0.3122**

## Interpretation

Across this corpus, Strategy B consistently increases the target chunk's
similarity score. That does not change top-1 ranking in this benchmark because
the corpus is small and the correct answer is already easy to retrieve, but it
does show that the expanded query is semantically closer to the intended chunk.

That distinction matters. On a larger corpus, the difference between "finds the
right chunk somewhere near the top" and "separates the right chunk clearly from
nearby distractors" is often what determines whether retrieval is reliable.

The mock expander is still deterministic and local, but it is not limited to
exact benchmark strings. It uses semantic trigger rules so paraphrases such as
"lost laptop" and "bad release" map to the same retrieval intent. That makes
the comparison more credible than a benchmark wired only to a few fixed prompts.

For production, this benchmark would be a starting point rather than a final
evaluation. A stronger retrieval evaluation loop would add a larger labeled
query set, harder distractors, and broader rank-aware metrics such as
Recall@k, MRR, and nDCG@k.
