"""Тесты индексирования (indexer.py).

Используют mock-эмбеддинги для ускорения без загрузки реальной модели.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from semantic_search.indexer import Indexer, _tokenize
from semantic_search.models import Document


def _make_mock_encoder(dim: int = 32) -> MagicMock:
    """Создать mock-энкодер с детерминированными случайными векторами."""
    enc = MagicMock()

    def encode_document_with_chunking(text: str) -> np.ndarray:
        rng = np.random.RandomState(abs(hash(text)) % (2**31))
        v = rng.randn(dim).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    enc.encode_document_with_chunking.side_effect = encode_document_with_chunking
    enc.dim = dim
    return enc


def _make_docs(n: int = 5) -> list[Document]:
    return [
        Document(
            id=f"doc_{i}",
            title=f"Документ {i}",
            text=f"Текст документа {i} о семантическом поиске и нейронных сетях.",
        )
        for i in range(n)
    ]


@pytest.fixture
def indexer() -> Indexer:
    return Indexer(_make_mock_encoder())


def test_tokenize_russian():
    tokens = _tokenize("Семантический поиск по тексту")
    assert "семантический" in tokens
    assert "поиск" in tokens


def test_tokenize_mixed():
    tokens = _tokenize("Hybrid search в Python")
    assert "hybrid" in tokens
    assert "search" in tokens
    assert "python" in tokens


def test_index_basic(indexer: Indexer):
    docs = _make_docs(3)
    idx = indexer.index("user1", docs)
    assert idx.n_docs == 3
    assert idx.bm25 is not None
    assert idx.faiss_index is not None
    assert idx.embeddings is not None
    assert idx.profile_vector is None  # нет профиля


def test_index_with_profile(indexer: Indexer):
    docs = _make_docs(4)
    idx = indexer.index("user2", docs, profile_doc_ids=["doc_0", "doc_1"])
    assert idx.profile_vector is not None
    assert idx.profile_vector.shape == (32,)


def test_index_empty_raises(indexer: Indexer):
    with pytest.raises(ValueError, match="пустым"):
        indexer.index("user3", [])


def test_get_existing(indexer: Indexer):
    docs = _make_docs(2)
    indexer.index("user4", docs)
    idx = indexer.get("user4")
    assert idx is not None
    assert idx.n_docs == 2


def test_get_missing(indexer: Indexer):
    assert indexer.get("nonexistent") is None


def test_delete(indexer: Indexer):
    docs = _make_docs(2)
    indexer.index("user5", docs)
    assert indexer.delete("user5") is True
    assert indexer.get("user5") is None
    assert indexer.delete("user5") is False  # повторное удаление


def test_snippet(indexer: Indexer):
    docs = _make_docs(3)
    idx = indexer.index("user6", docs)
    snippet = idx.get_snippet("doc_0", max_len=10)
    assert len(snippet) <= 11  # 10 + "…"


def test_index_overwrites(indexer: Indexer):
    """Повторная индексация перезаписывает предыдущий индекс."""
    docs_a = _make_docs(2)
    docs_b = _make_docs(5)
    indexer.index("user7", docs_a)
    indexer.index("user7", docs_b)
    idx = indexer.get("user7")
    assert idx is not None
    assert idx.n_docs == 5
