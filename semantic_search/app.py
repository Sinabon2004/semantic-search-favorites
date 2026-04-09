"""FastAPI-приложение подсистемы семантического поиска.

Endpoints:
- POST /api/v1/index  — индексирование избранного
- POST /api/v1/search — поиск по запросу
- DELETE /api/v1/index/{user_id} — удаление индекса
- GET /health — статус сервиса
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException

from semantic_search.embeddings import EmbeddingModel
from semantic_search.indexer import Indexer
from semantic_search.models import (
    HealthResponse,
    IndexRequest,
    IndexResponse,
    SearchRequest,
    SearchResponse,
)
from semantic_search.searcher import HybridSearcher


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Инициализация при запуске: загрузка модели и создание компонентов."""
    encoder = EmbeddingModel()
    app.state.encoder = encoder
    app.state.indexer = Indexer(encoder)
    app.state.searcher = HybridSearcher(encoder)
    yield
    # Освобождение ресурсов при остановке (при необходимости)


app = FastAPI(
    title="Semantic Search Favorites",
    description="Подсистема семантического поиска по избранному контенту",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["service"])
async def health() -> HealthResponse:
    """Проверка доступности сервиса."""
    return HealthResponse()


@app.post("/api/v1/index", response_model=IndexResponse, tags=["search"])
async def index_documents(request: IndexRequest) -> IndexResponse:
    """Проиндексировать корпус избранного пользователя.

    Строит BM25-индекс, FAISS-индекс и вектор профиля интересов.
    Предыдущий индекс пользователя перезаписывается.
    """
    indexer: Indexer = app.state.indexer
    try:
        user_index = indexer.index(
            user_id=request.user_id,
            documents=request.documents,
            profile_doc_ids=request.profile_doc_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return IndexResponse(
        user_id=request.user_id,
        indexed_count=user_index.n_docs,
        profile_size=len(request.profile_doc_ids),
    )


@app.post("/api/v1/search", response_model=SearchResponse, tags=["search"])
async def search(request: SearchRequest) -> SearchResponse:
    """Выполнить поиск по запросу в корпусе избранного пользователя.

    Поддерживает три метода:
    - bm25: лексический baseline (метод A);
    - dense: семантический baseline (метод B);
    - hybrid: гибрид + профиль интересов (метод C).
    """
    indexer: Indexer = app.state.indexer
    searcher: HybridSearcher = app.state.searcher

    user_index = indexer.get(request.user_id)
    if user_index is None:
        raise HTTPException(
            status_code=404,
            detail=f"Индекс пользователя '{request.user_id}' не найден. Сначала вызовите POST /api/v1/index.",
        )

    results, timing_ms = searcher.search(
        index=user_index,
        query=request.query,
        k=request.k,
        method=request.method,
        alpha=request.alpha,
        gamma=request.gamma,
    )

    return SearchResponse(
        query=request.query,
        method=request.method,
        results=results,
        total_docs=user_index.n_docs,
        timing_ms=round(timing_ms, 2),
    )


@app.delete("/api/v1/index/{user_id}", status_code=204, tags=["search"])
async def delete_index(user_id: str) -> None:
    """Удалить индекс пользователя."""
    indexer: Indexer = app.state.indexer
    deleted = indexer.delete(user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Индекс пользователя '{user_id}' не найден.")
