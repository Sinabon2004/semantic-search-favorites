"""Тесты модуля гибридного ранжирования (searcher.py).

Используют mock-энкодер для ускорения без загрузки реальной модели.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from semantic_search.indexer import Indexer
from semantic_search.models import Document
from semantic_search.searcher import HybridSearcher, _min_max_norm


def _make_mock_encoder(dim: int = 32) -> MagicMock:
    enc = MagicMock()

    def encode_document_with_chunking(text: str) -> np.ndarray:
        rng = np.random.RandomState(abs(hash(text)) % (2**31))
        v = rng.randn(dim).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def encode_query(query: str) -> np.ndarray:
        rng = np.random.RandomState(abs(hash(query)) % (2**31))
        v = rng.randn(1, dim).astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-9)
        return v

    enc.encode_document_with_chunking.side_effect = encode_document_with_chunking
    enc.encode_query.side_effect = encode_query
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
def setup():
    enc = _make_mock_encoder()
    indexer = Indexer(enc)
    searcher = HybridSearcher(enc)
    docs = _make_docs(5)
    idx = indexer.index("user1", docs, profile_doc_ids=["doc_0", "doc_1"])
    return searcher, idx


def test_min_max_norm_range():
    arr = np.array([1.0, 3.0, 5.0])
    normed = _min_max_norm(arr)
    assert normed.min() == pytest.approx(0.0)
    assert normed.max() == pytest.approx(1.0)


def test_min_max_norm_uniform():
    """При нулевом диапазоне возвращает нули."""
    arr = np.array([2.0, 2.0, 2.0])
    normed = _min_max_norm(arr)
    assert np.allclose(normed, 0.0)


def test_search_bm25_returns_k(setup):
    searcher, idx = setup
    results, timing = searcher.search(idx, "семантический поиск", k=3, method="bm25")
    assert len(results) == 3
    assert timing > 0


def test_search_dense_returns_k(setup):
    searcher, idx = setup
    results, _ = searcher.search(idx, "нейронные сети", k=3, method="dense")
    assert len(results) == 3


def test_search_hybrid_returns_k(setup):
    searcher, idx = setup
    results, _ = searcher.search(idx, "поиск по тексту", k=3, method="hybrid")
    assert len(results) == 3


def test_search_hybrid_sorted(setup):
    """Результаты отсортированы по убыванию score."""
    searcher, idx = setup
    results, _ = searcher.search(idx, "поиск", k=5, method="hybrid")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_scores_breakdown(setup):
    """ScoresBreakdown содержит все поля."""
    searcher, idx = setup
    results, _ = searcher.search(idx, "документ", k=2, method="hybrid")
    for r in results:
        assert r.scores_breakdown.bm25 >= 0.0
        assert r.scores_breakdown.semantic >= 0.0
        assert r.scores_breakdown.combined >= 0.0


def test_search_invalid_method(setup):
    searcher, idx = setup
    with pytest.raises(ValueError, match="Неизвестный метод"):
        searcher.search(idx, "запрос", method="unknown")


def test_search_k_capped(setup):
    """k не превышает число документов."""
    searcher, idx = setup
    results, _ = searcher.search(idx, "поиск", k=100, method="bm25")
    assert len(results) == idx.n_docs


def test_search_no_profile_no_personal(setup):
    """При отсутствии профиля personal=None в breakdown."""
    enc = _make_mock_encoder()
    from semantic_search.indexer import Indexer

    indexer2 = Indexer(enc)
    searcher2 = HybridSearcher(enc)
    docs = _make_docs(3)
    idx2 = indexer2.index("u", docs)  # без профиля
    results, _ = searcher2.search(idx2, "текст", k=2, method="hybrid", gamma=0.3)
    # gamma не применяется без профиля
    for r in results:
        assert r.scores_breakdown.personal is None
