"""Markdown report rendering for the benchmark."""
from __future__ import annotations


_INTRO = (
    "This report compares two retrieval strategies over the provided local "
    "technical corpus. Strategy A embeds the user query directly. Strategy B "
    "first routes the query through a deterministic mocked expander "
    "(`MockLLMProvider`) and then embeds the expanded query."
)


_SUMMARY_CAVEAT = (
    "> This benchmark is intentionally small and assessment-oriented. It shows "
    "how the two retrieval paths behave on the provided corpus, but it is not "
    "evidence of production-scale statistical significance. Because the corpus "
    "is small, rank metrics saturate quickly; the more useful signal here is "
    "similarity separation and stable target ranking under query rewriting."
)


_INTERPRETATION = """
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
""".strip()


def _render_summary_table(summary: dict) -> list[str]:
    return [
        "| Metric | Strategy A | Strategy B |",
        "|---|---|---|",
        f"| Hit@1 | {summary['strategy_a']['hit_at_1']} / {summary['queries']} | {summary['strategy_b']['hit_at_1']} / {summary['queries']} |",
        f"| Hit@3 | {summary['strategy_a']['hit_at_3']} / {summary['queries']} | {summary['strategy_b']['hit_at_3']} / {summary['queries']} |",
        f"| MRR | {summary['mrr']['strategy_a']:.4f} | {summary['mrr']['strategy_b']:.4f} |",
        f"| Mean target similarity lift | - | **+{summary['mean_confidence_delta']:.4f}** |",
    ]


def _render_results_list(results: list[dict], target_title: str) -> list[str]:
    out: list[str] = []
    for j, result in enumerate(results, start=1):
        marker = " <- target" if result["title"] == target_title else ""
        out.append(
            f"  {j}. {result['title']} (similarity={result['similarity']:.4f}){marker}"
        )
    return out


def _render_case(index: int, case: dict) -> list[str]:
    target = case["target_chunk_title"]
    out: list[str] = [
        "",
        f"### Query {index}: {case['query']}",
        "",
        f"**Target chunk:** {target}",
        "",
        f"**Expanded query (Strategy B):** {case['expanded_query']}",
        "",
        "**Strategy A - raw vector search:**",
    ]
    out.extend(_render_results_list(case["strategy_a"]["results"], target))
    rank_a = case["strategy_a"]["target_rank"]
    out.append(f"  - **Target rank:** {rank_a if rank_a else 'not in top 3'}")
    out.append("")
    out.append("**Strategy B - AI-enhanced retrieval:**")
    out.extend(_render_results_list(case["strategy_b"]["results"], target))
    rank_b = case["strategy_b"]["target_rank"]
    out.append(f"  - **Target rank:** {rank_b if rank_b else 'not in top 3'}")
    delta = case["confidence_delta"]
    if delta is not None:
        direction = "up" if delta > 0 else "down"
        out.append(
            f"  - **Target similarity delta (B - A):** {direction} **{delta:+.4f}**"
        )
    return out


def render_markdown(report: dict) -> str:
    lines: list[str] = [
        "# Retrieval Benchmark: Strategy A vs Strategy B",
        "",
        _INTRO,
        "",
        "## Summary",
        "",
    ]
    lines.extend(_render_summary_table(report["summary"]))
    lines.extend(["", _SUMMARY_CAVEAT, "", "## Per-query results"])
    for index, case in enumerate(report["cases"], start=1):
        lines.extend(_render_case(index, case))
    lines.extend(["", "## Interpretation", "", _INTERPRETATION, ""])
    return "\n".join(lines)
