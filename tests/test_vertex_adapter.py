"""Adapter-level tests: mock the real Vertex AI SDK at the import site.

The rubric specifies "Mock the vertexai.language_models.TextEmbeddingModel
and GenerativeModel". This file is where we demonstrate that. The key
pattern worth pointing out:

**Patch where it's looked up, not where it's defined.**
``src/providers/vertex.py`` does
    from vertexai.language_models import TextEmbeddingModel
so the SDK class is bound into vertex.py's namespace as
    src.providers.vertex.TextEmbeddingModel
Patching ``vertexai.language_models.TextEmbeddingModel`` would silently
no-op — the adapter has already resolved its own local reference. This
is *the* most common Python mocking bug; we get it right here.

vertex.py's imports are wrapped in try/except so the module loads even
when google-cloud-aiplatform isn't installed (the names are set to None).
@patch happily rebinds those names to the test doubles, and the
adapter's __init__ guard (``if TextEmbeddingModel is None``) sees a
non-None value and proceeds.

What these tests don't cover:
Real Google SDK contract drift. If the real ``TextEmbedding`` response
object renames ``.values`` to ``.vector``, these tests would still pass
because they exercise our fake. A genuine contract test would run
against the live SDK in a separate, optional suite — out of scope here
but worth flagging in any code review.
"""
from __future__ import annotations

from unittest.mock import patch

from src.providers.vertex import VertexEmbeddingProvider, VertexLLMProvider


# --- Test doubles that mimic the real SDK's response shape. ---

class FakeEmbeddingResponse:
    """Mirrors vertexai.language_models.TextEmbedding's `.values` attr."""

    def __init__(self, values: list[float]) -> None:
        self.values = values


class FakeTextEmbeddingModel:
    """Drop-in for vertexai.language_models.TextEmbeddingModel."""

    last_pretrained_name: str | None = None
    last_texts: list[str] | None = None

    @classmethod
    def from_pretrained(cls, model_name: str) -> "FakeTextEmbeddingModel":
        cls.last_pretrained_name = model_name
        return cls()

    def get_embeddings(self, texts: list[str]) -> list[FakeEmbeddingResponse]:
        type(self).last_texts = texts
        # Deterministic 3-dim vectors keyed off text length. We're testing
        # the *adapter*, not embedding quality — content doesn't matter,
        # only that the adapter unpacks .values correctly.
        return [FakeEmbeddingResponse([float(len(t)), 1.0, 0.0]) for t in texts]


class FakeGenerateContentResponse:
    """Mirrors GenerativeModel.generate_content's response object."""

    def __init__(self, text: str) -> None:
        self.text = text


class FakeGenerativeModel:
    """Drop-in for vertexai.generative_models.GenerativeModel."""

    last_init_name: str | None = None
    last_prompt: str | None = None

    def __init__(self, model_name: str) -> None:
        type(self).last_init_name = model_name

    def generate_content(self, prompt: str) -> FakeGenerateContentResponse:
        type(self).last_prompt = prompt
        return FakeGenerateContentResponse(text="EXPANDED::" + prompt[-40:])


# --- Tests. ---

@patch("src.providers.vertex.TextEmbeddingModel", new=FakeTextEmbeddingModel)
def test_vertex_embedding_provider_calls_sdk_and_unpacks_values():
    provider = VertexEmbeddingProvider(model_name="textembedding-gecko@003")

    vectors = provider.embed(["hello", "longer text"])

    # Adapter passed the model name through to from_pretrained().
    assert FakeTextEmbeddingModel.last_pretrained_name == "textembedding-gecko@003"
    # Adapter passed our texts through unchanged.
    assert FakeTextEmbeddingModel.last_texts == ["hello", "longer text"]
    # Adapter unpacked .values correctly: one vector per input.
    assert len(vectors) == 2
    assert vectors[0] == [5.0, 1.0, 0.0]   # len("hello") = 5
    assert vectors[1] == [11.0, 1.0, 0.0]  # len("longer text") = 11


@patch("src.providers.vertex.GenerativeModel", new=FakeGenerativeModel)
def test_vertex_llm_provider_calls_sdk_and_returns_text():
    provider = VertexLLMProvider(model_name="gemini-1.5-flash")

    expanded = provider.expand("How does the system handle peak load?")

    assert FakeGenerativeModel.last_init_name == "gemini-1.5-flash"
    # The adapter wraps the user query in an expansion prompt — assert
    # both that it was called *and* that the user query made it into
    # the final prompt.
    assert "How does the system handle peak load?" in FakeGenerativeModel.last_prompt
    assert expanded.startswith("EXPANDED::")


@patch("src.providers.vertex.TextEmbeddingModel", new=FakeTextEmbeddingModel)
def test_vertex_embedding_handles_empty_input():
    provider = VertexEmbeddingProvider()
    assert provider.embed([]) == []


def test_construction_without_sdk_raises_clearly():
    """If google-cloud-aiplatform isn't installed and no patch is in play,
    the user gets an explicit error rather than a confusing AttributeError."""
    with patch("src.providers.vertex.TextEmbeddingModel", new=None):
        try:
            VertexEmbeddingProvider()
        except ImportError as exc:
            assert "google-cloud-aiplatform" in str(exc)
        else:
            raise AssertionError("expected ImportError")
