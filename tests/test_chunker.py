from src.chunker import chunk_markdown


SAMPLE = """# Top-Level Title

This preamble should be ignored.

## First Section
Body of the first section.

## Second Section
Body of the second section, spanning
multiple lines.

## Third Section
Final section body.
"""


def test_chunk_count_matches_h2_headers():
    chunks = chunk_markdown(SAMPLE)
    assert len(chunks) == 3


def test_chunk_titles_are_extracted():
    chunks = chunk_markdown(SAMPLE)
    assert [c.title for c in chunks] == [
        "First Section",
        "Second Section",
        "Third Section",
    ]


def test_chunk_text_includes_header_for_embedding_signal():
    chunks = chunk_markdown(SAMPLE)
    assert chunks[0].text.startswith("## First Section")


def test_chunk_text_does_not_bleed_into_next_section():
    chunks = chunk_markdown(SAMPLE)
    assert "Second Section" not in chunks[0].text
    assert "Third Section" not in chunks[1].text


def test_empty_document_returns_empty_list():
    assert chunk_markdown("") == []


def test_document_without_h2_returns_empty_list():
    assert chunk_markdown("# Only H1\n\nSome body text.") == []


def test_chunk_ids_are_stable_and_ordered():
    chunks = chunk_markdown(SAMPLE)
    assert [c.chunk_id for c in chunks] == ["chunk_00", "chunk_01", "chunk_02"]
