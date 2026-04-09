"""Pydantic-схемы для API запросов и ответов."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    """Документ избранного пользователя."""

    id: str = Field(..., description="Уникальный идентификатор документа")
    title: str = Field(..., description="Заголовок документа")
    text: str = Field(..., description="Основной текст документа")
    metadata: dict = Field(default_factory=dict, description="Дополнительные метаданные")


class IndexRequest(BaseModel):
    """Запрос на индексирование избранного."""

    user_id: str = Field(..., description="Идентификатор пользователя")
    documents: list[Document] = Field(..., description="Список документов для индексации")
    profile_doc_ids: list[str] = Field(
        default_factory=list,
        description="ID документов для построения профиля интересов",
    )


class IndexResponse(BaseModel):
    """Ответ на индексирование."""

    user_id: str
    indexed_count: int
    profile_size: int
    status: str = "ok"


class SearchRequest(BaseModel):
    """Запрос поиска по избранному."""

    user_id: str = Field(..., description="Идентификатор пользователя")
    query: str = Field(..., description="Текст запроса")
    k: int = Field(default=10, ge=1, le=100, description="Число результатов")
    method: Literal["bm25", "dense", "hybrid"] = Field(
        default="hybrid",
        description="Метод ранжирования: bm25 | dense | hybrid",
    )
    alpha: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Вес лексического канала (0=только dense, 1=только BM25)",
    )
    gamma: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Вес персонального канала",
    )


class ScoresBreakdown(BaseModel):
    """Разбивка итогового скора по компонентам."""

    bm25: float
    semantic: float
    personal: float | None
    combined: float


class SearchResult(BaseModel):
    """Один элемент результата поиска."""

    doc_id: str
    title: str
    snippet: str
    score: float
    scores_breakdown: ScoresBreakdown


class SearchResponse(BaseModel):
    """Ответ на поисковый запрос."""

    query: str
    method: str
    results: list[SearchResult]
    total_docs: int
    timing_ms: float


class HealthResponse(BaseModel):
    """Статус сервиса."""

    status: str = "ok"
    service: str = "semantic-search-favorites"
    version: str = "0.1.0"
