"""Модуль получения векторных представлений текста.

Использует sentence-transformers с моделью intfloat/multilingual-e5-small.
Поддерживает русскоязычный и смешанный (RU/EN) контент.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

# Модель: multilingual-e5-small — баланс качества и скорости для RU/EN
MODEL_NAME = "intfloat/multilingual-e5-small"

# Префиксы, требуемые моделью E5
_QUERY_PREFIX = "query: "
_PASSAGE_PREFIX = "passage: "

# Параметры фрагментации
CHUNK_SIZE = 256  # символов (не токенов, для простоты)
CHUNK_OVERLAP = 32


def _split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Разбить длинный текст на перекрывающиеся фрагменты.

    Args:
        text: Исходный текст документа.
        size: Длина фрагмента в символах.
        overlap: Перекрытие между соседними фрагментами.

    Returns:
        Список фрагментов. Минимум один фрагмент даже для коротких текстов.
    """
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return chunks


class EmbeddingModel:
    """Обёртка над sentence-transformers для получения нормированных эмбеддингов.

    Attributes:
        model_name: Идентификатор модели на HuggingFace Hub.
        dim: Размерность выходного вектора.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim: int = self._model.get_sentence_embedding_dimension()  # type: ignore[assignment]

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Получить матрицу L2-нормированных эмбеддингов для документов.

        Args:
            texts: Список текстов документов.
            batch_size: Размер батча для инференса.

        Returns:
            Матрица формы [n, dim], L2-нормированная (для cosine = dot product).
        """
        prefixed = [_PASSAGE_PREFIX + t for t in texts]
        vecs = self._model.encode(prefixed, batch_size=batch_size, normalize_embeddings=True)
        return np.array(vecs, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Получить L2-нормированный вектор запроса.

        Args:
            query: Текст поискового запроса.

        Returns:
            Вектор формы [1, dim].
        """
        prefixed = [_QUERY_PREFIX + query]
        vec = self._model.encode(prefixed, normalize_embeddings=True)
        return np.array(vec, dtype=np.float32)

    def encode_document_with_chunking(self, text: str) -> np.ndarray:
        """Получить агрегированный эмбеддинг длинного документа через фрагментацию.

        Текст разбивается на перекрывающиеся фрагменты, каждый фрагмент
        кодируется, затем векторы усредняются и нормируются.

        Args:
            text: Полный текст документа.

        Returns:
            Нормированный вектор формы [dim].
        """
        chunks = _split_into_chunks(text)
        chunk_vecs = self.encode_documents(chunks)  # [n_chunks, dim]
        agg = chunk_vecs.mean(axis=0)  # усреднение — базовое правило агрегации
        norm = np.linalg.norm(agg)
        if norm > 0:
            agg = agg / norm
        return agg.astype(np.float32)
