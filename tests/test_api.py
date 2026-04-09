"""Интеграционные тесты FastAPI-приложения.

Используют mock-энкодер, загруженный через app.state,
чтобы не загружать реальную модель в CI.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


def _make_mock_encoder(dim: int = 32) -> MagicMock:
    enc = MagicMock()

    def encode_document_with_chunking(text: str) -> np.ndarray:
        rng = np.random.RandomState(abs(hash(text)) % (2**31))
        v = rng.randn(dim).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def encode_query(query: str) -> np.ndarray:
        rng = np.random.RandomState(abs(hash(query)) % (2**31))
        v = rng.randn(1, dim).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    enc.encode_document_with_chunking.side_effect = encode_document_with_chunking
    enc.encode_query.side_effect = encode_query
    enc.dim = dim
    return enc


@pytest.fixture
def client():
    """Создать тестового клиента с mock-энкодером."""
    mock_enc = _make_mock_encoder()
    with patch("semantic_search.app.EmbeddingModel", return_value=mock_enc):
        from semantic_search.app import app
        from semantic_search.embeddings import EmbeddingModel
        from semantic_search.indexer import Indexer
        from semantic_search.searcher import HybridSearcher

        with TestClient(app) as c:
            # Инжектируем mock напрямую в app.state
            c.app.state.encoder = mock_enc
            c.app.state.indexer = Indexer(mock_enc)
            c.app.state.searcher = HybridSearcher(mock_enc)
            yield c


SAMPLE_DOCS = [
    {"id": "d1", "title": "Семантический поиск", "text": "Поиск по смыслу с использованием эмбеддингов.", "metadata": {}},
    {"id": "d2", "title": "BM25 алгоритм", "text": "Лексический поиск на основе TF-IDF и длины документа.", "metadata": {}},
    {"id": "d3", "title": "FAISS индекс", "text": "Приближённый поиск ближайших соседей в пространстве векторов.", "metadata": {}},
    {"id": "d4", "title": "Трансформеры", "text": "Нейронные сети на основе механизма внимания.", "metadata": {}},
    {"id": "d5", "title": "Python для NLP", "text": "Библиотеки для обработки текста на Python.", "metadata": {}},
]


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "semantic-search-favorites"


def test_index_success(client):
    resp = client.post("/api/v1/index", json={
        "user_id": "user1",
        "documents": SAMPLE_DOCS,
        "profile_doc_ids": ["d1", "d2"],
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["indexed_count"] == 5
    assert data["profile_size"] == 2
    assert data["status"] == "ok"


def test_index_empty_raises(client):
    resp = client.post("/api/v1/index", json={
        "user_id": "user_empty",
        "documents": [],
    })
    assert resp.status_code == 422


def test_search_not_indexed(client):
    resp = client.post("/api/v1/search", json={
        "user_id": "unknown_user",
        "query": "поиск",
    })
    assert resp.status_code == 404


def test_search_bm25(client):
    client.post("/api/v1/index", json={"user_id": "u2", "documents": SAMPLE_DOCS})
    resp = client.post("/api/v1/search", json={
        "user_id": "u2",
        "query": "лексический поиск",
        "k": 3,
        "method": "bm25",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == 3
    assert data["method"] == "bm25"


def test_search_dense(client):
    client.post("/api/v1/index", json={"user_id": "u3", "documents": SAMPLE_DOCS})
    resp = client.post("/api/v1/search", json={
        "user_id": "u3",
        "query": "нейронные сети внимание",
        "k": 3,
        "method": "dense",
    })
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 3


def test_search_hybrid(client):
    client.post("/api/v1/index", json={
        "user_id": "u4",
        "documents": SAMPLE_DOCS,
        "profile_doc_ids": ["d1"],
    })
    resp = client.post("/api/v1/search", json={
        "user_id": "u4",
        "query": "семантический поиск векторы",
        "k": 5,
        "method": "hybrid",
        "alpha": 0.5,
        "gamma": 0.3,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == 5
    assert data["total_docs"] == 5


def test_search_results_sorted(client):
    client.post("/api/v1/index", json={"user_id": "u5", "documents": SAMPLE_DOCS})
    resp = client.post("/api/v1/search", json={
        "user_id": "u5",
        "query": "поиск",
        "k": 5,
        "method": "hybrid",
    })
    scores = [r["score"] for r in resp.json()["results"]]
    assert scores == sorted(scores, reverse=True)


def test_delete_index(client):
    client.post("/api/v1/index", json={"user_id": "u6", "documents": SAMPLE_DOCS})
    resp = client.delete("/api/v1/index/u6")
    assert resp.status_code == 204
    # После удаления поиск возвращает 404
    resp = client.post("/api/v1/search", json={"user_id": "u6", "query": "поиск"})
    assert resp.status_code == 404


def test_delete_nonexistent(client):
    resp = client.delete("/api/v1/index/nonexistent")
    assert resp.status_code == 404
