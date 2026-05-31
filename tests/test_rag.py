from types import SimpleNamespace

from src.ingest import chunk_text
from src.optimizer import STOPWORDS, load_trainset, validate_answer
from src.rag import GenerateSearchQuery


def _stub(answer: str) -> SimpleNamespace:
    return SimpleNamespace(answer=answer)


def test_signature_has_correct_fields():
    assert "question" in GenerateSearchQuery.input_fields
    assert "context" in GenerateSearchQuery.input_fields
    assert "query" in GenerateSearchQuery.output_fields


def test_chunk_text_splits_on_paragraph_breaks():
    text = "A" * 500 + "\n\n" + "B" * 500
    chunks = chunk_text(text, max_chars=500, overlap=100)
    assert len(chunks) >= 2
    assert all(len(c) <= 700 for c in chunks)


def test_chunk_text_handles_short_text():
    text = "short paragraph"
    chunks = chunk_text(text, max_chars=500, overlap=100)
    assert len(chunks) == 1
    assert chunks[0] == "short paragraph"


def test_trainset_loads():
    trainset = load_trainset()
    assert len(trainset) > 0
    assert all(hasattr(ex, "question") and hasattr(ex, "answer") for ex in trainset)


def test_validate_answer_strict_match():
    assert validate_answer(_stub("LumQL is the query language"), _stub("LumQL is the query language used by Lumina")) is True


def test_validate_answer_rejects_low_overlap():
    assert validate_answer(_stub("Apache 2.0 license"), _stub("MIT license")) is False


def test_validate_answer_stopword_filter():
    """Stopword-only matches should NOT count as a real answer."""
    assert validate_answer(_stub("Apache 2.0"), _stub("the the the the")) is False


def test_stopwords_filter_dedupes():
    assert "than" in STOPWORDS
    assert "the" in STOPWORDS
