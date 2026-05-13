"""Markdown-aware paragraph chunker.

For this corpus (6 self-contained sections under H2 headers), splitting
on H2 boundaries produces semantically coherent chunks. A token-window
splitter with overlap would be the right move for prose documents an
order of magnitude larger — see README "Chunking choice".
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str


_H2 = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def chunk_markdown(markdown: str) -> list[Chunk]:
    """Split a markdown document into one chunk per H2 section.

    The chunk text includes the H2 heading so the heading's keywords
    contribute to the embedding. Content above the first H2 (the H1
    title block) is ignored as preamble.
    """
    matches = list(_H2.finditer(markdown))
    if not matches:
        return []

    chunks: list[Chunk] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        section = markdown[start:end].strip()
        title = match.group(1).strip()
        chunk_id = f"chunk_{i:02d}"
        chunks.append(Chunk(chunk_id=chunk_id, title=title, text=section))
    return chunks
