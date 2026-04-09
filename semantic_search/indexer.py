"""Модуль индексирования корпуса избранного пользователя.

Строит два параллельных индекса:
- BM25Okapi (rank-bm25) — лексический канал;
- FAISS IndexFlatIP — семантический канал.

Дополнительно вычисляет вектор профиля интересов пользователя
как среднее эмбеддингов документов из подмножества profile_doc_ids.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from semantic_search.embeddings import EmbeddingModel
from semantic_search.models import Document


def _tokenize(text: str) -> list[str]:
    """Простая токенизация: нижний регистр, разбивка по не-буквенным символам.

    Args:
        text: Исходный текст.

    Returns:
        Список токенов.
    """
    return re.findall(r"[а-яёa-z]+", text.lower())


@dataclass
class UserIndex:
    """Индекс одного пользователя.

    Attributes:
        user_id: Идентификатор пользователя.
        doc_ids: Упорядоченный список ID документов (соответствует строкам FAISS).
        doc_titles: Заголовки документов.
        doc_texts: Тексты документов (для сниппетов).
        bm25: BM25-индекс по токенизированным текстам.
        faiss_index: FAISS IndexFlatIP на нормированных эмбеддингах.
        embeddings: Матрица нормированных эмбеддингов [n_docs, dim].
        profile_vector: Усреднённый вектор профиля интересов или None.
    """

    user_id: str
    doc_ids: list[str] = field(default_factory=list)
    doc_titles: list[str] = field(default_factory=list)
    doc_texts: list[str] = field(default_factory=list)
    bm25: BM25Okapi | None = None
    faiss_index: faiss.IndexFlatIP | None = None
    embeddings: np.ndarray | None = None
    profile_vector: np.ndarray | None = None

    @property
    def n_docs(self) -> int:
        """Количество проиндексированных документов."""
        return len(self.doc_ids)

    def get_snippet(self, doc_id: str, max_len: int = 200) -> str:
        """Вернуть первые max_len символов текста документа.

        Args:
            doc_id: ID документа.
            max_len: Максимальная длина сниппета.

        Returns:
            Обрезанный текст или пустая строка.
        """
        if doc_id not in self.doc_ids:
            return ""
        idx = self.doc_ids.index(doc_id)
        text = self.doc_texts[idx]
        return text[:max_len] + ("…" if len(text) > max_len else "")


class Indexer:
    """Строит и хранит индексы для каждого пользователя.

    Attributes:
        _encoder: Модель эмбеддингов.
        _user_indices: Словарь user_id → UserIndex.
    """

    def __init__(self, encoder: EmbeddingModel) -> None:
        self._encoder = encoder
        self._user_indices: dict[str, UserIndex] = {}

    def index(
        self,
        user_id: str,
        documents: list[Document],
        profile_doc_ids: list[str] | None = None,
    ) -> UserIndex:
        """Проиндексировать корпус избранного пользователя.

        Строит BM25-индекс и FAISS-индекс, вычисляет вектор профиля.
        Предыдущий индекс пользователя перезаписывается.

        Args:
            user_id: Идентификатор пользователя.
            documents: Список документов для индексации.
            profile_doc_ids: Подмножество ID для построения профиля интересов.

        Returns:
            Новый UserIndex.

        Raises:
            ValueError: Если список документов пустой.
        """
        if not documents:
            raise ValueError("Список документов не может быть пустым.")

        profile_doc_ids = profile_doc_ids or []

        # --- BM25 ---
        tokenized_corpus = [_tokenize(f"{doc.title} {doc.text}") for doc in documents]
        bm25 = BM25Okapi(tokenized_corpus)

        # --- Эмбеддинги ---
        # Для каждого документа получаем агрегированный вектор через chunking
        all_vecs: list[np.ndarray] = []
        for doc in documents:
            combined = f"{doc.title}. {doc.text}"
            vec = self._encoder.encode_document_with_chunking(combined)
            all_vecs.append(vec)

        embeddings = np.stack(all_vecs, axis=0)  # [n_docs, dim]

        # --- FAISS ---
        dim = embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(dim)  # Inner Product = cosine на нормированных
        faiss_index.add(embeddings)

        # --- Профиль интересов ---
        profile_vector: np.ndarray | None = None
        if profile_doc_ids:
            doc_id_to_idx = {doc.id: i for i, doc in enumerate(documents)}
            profile_vecs = [
                embeddings[doc_id_to_idx[pid]]
                for pid in profile_doc_ids
                if pid in doc_id_to_idx
            ]
            if profile_vecs:
                pv = np.stack(profile_vecs, axis=0).mean(axis=0)
                norm = np.linalg.norm(pv)
                if norm > 0:
                    pv = pv / norm
                profile_vector = pv.astype(np.float32)

        idx = UserIndex(
            user_id=user_id,
            doc_ids=[doc.id for doc in documents],
            doc_titles=[doc.title for doc in documents],
            doc_texts=[doc.text for doc in documents],
            bm25=bm25,
            faiss_index=faiss_index,
            embeddings=embeddings,
            profile_vector=profile_vector,
        )
        self._user_indices[user_id] = idx
        return idx

    def get(self, user_id: str) -> UserIndex | None:
        """Вернуть индекс пользователя или None, если не проиндексирован.

        Args:
            user_id: Идентификатор пользователя.
        """
        return self._user_indices.get(user_id)

    def delete(self, user_id: str) -> bool:
        """Удалить индекс пользователя.

        Args:
            user_id: Идентификатор пользователя.

        Returns:
            True, если индекс был удалён; False, если не найден.
        """
        if user_id in self._user_indices:
            del self._user_indices[user_id]
            return True
        return False
