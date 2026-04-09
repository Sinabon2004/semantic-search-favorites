"""Модуль гибридного ранжирования (методы A, B, C).

Реализует три метода:
- A: BM25 (лексический baseline);
- B: Dense (семантический baseline);
- C: Hybrid + profile (основной метод).
"""

from __future__ import annotations

import re
import time

import numpy as np

from semantic_search.embeddings import EmbeddingModel
from semantic_search.indexer import UserIndex
from semantic_search.models import ScoresBreakdown, SearchResult


def _tokenize(text: str) -> list[str]:
    """Токенизация запроса (должна совпадать с tokenize в indexer)."""
    return re.findall(r"[а-яёa-z]+", text.lower())


def _min_max_norm(arr: np.ndarray) -> np.ndarray:
    """Min-max нормировка массива скоров к диапазону [0, 1].

    При нулевом диапазоне возвращает нулевой массив.
    """
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class HybridSearcher:
    """Реализует методы ранжирования A, B и C.

    Attributes:
        _encoder: Модель эмбеддингов (должна совпадать с Indexer).
    """

    def __init__(self, encoder: EmbeddingModel) -> None:
        self._encoder = encoder

    def search(
        self,
        index: UserIndex,
        query: str,
        k: int = 10,
        method: str = "hybrid",
        alpha: float = 0.5,
        gamma: float = 0.3,
    ) -> tuple[list[SearchResult], float]:
        """Выполнить поиск по проиндексированному корпусу.

        Args:
            index: Индекс пользователя (результат Indexer.index).
            query: Текст поискового запроса.
            k: Число возвращаемых результатов.
            method: 'bm25' | 'dense' | 'hybrid'.
            alpha: Вес лексического канала в гибридном скоре (0–1).
            gamma: Вес персонального канала в итоговом скоре (0–1).

        Returns:
            Кортеж (список SearchResult, время выполнения в мс).

        Raises:
            ValueError: Если метод не поддерживается.
        """
        if method not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"Неизвестный метод: {method}. Допустимо: bm25, dense, hybrid.")

        t0 = time.perf_counter()
        n = index.n_docs
        actual_k = min(k, n)

        # --- Лексический скор (BM25) ---
        q_tokens = _tokenize(query)
        lex_raw = np.array(index.bm25.get_scores(q_tokens), dtype=np.float64)  # type: ignore[union-attr]
        lex_norm = _min_max_norm(lex_raw)

        # --- Семантический скор ---
        q_vec = self._encoder.encode_query(query)  # [1, dim]
        # Dot product нормированных векторов = cosine similarity
        sem_raw = (index.embeddings @ q_vec.T).squeeze()  # [n_docs]
        sem_raw = np.clip(sem_raw.astype(np.float64), -1.0, 1.0)
        sem_norm = _min_max_norm(sem_raw)

        # --- Гибридный скор (взвешенная сумма) ---
        if method == "bm25":
            hyb_scores = lex_norm
            alpha_used, gamma_used = 1.0, 0.0
        elif method == "dense":
            hyb_scores = sem_norm
            alpha_used, gamma_used = 0.0, 0.0
        else:  # hybrid
            hyb_scores = alpha * lex_norm + (1.0 - alpha) * sem_norm
            alpha_used, gamma_used = alpha, gamma

        # --- Персональная компонента ---
        pers_scores: np.ndarray | None = None
        if index.profile_vector is not None and gamma_used > 0 and method == "hybrid":
            pers_raw = (index.embeddings @ index.profile_vector).squeeze()  # [n_docs]
            pers_scores = np.clip(pers_raw.astype(np.float64), -1.0, 1.0)
            final_scores = (1.0 - gamma_used) * hyb_scores + gamma_used * pers_scores
        else:
            final_scores = hyb_scores

        # --- Топ-K ---
        top_indices = np.argsort(-final_scores)[:actual_k]
        timing_ms = (time.perf_counter() - t0) * 1000.0

        results: list[SearchResult] = []
        for pos, i in enumerate(top_indices):
            doc_id = index.doc_ids[i]
            breakdown = ScoresBreakdown(
                bm25=float(lex_norm[i]),
                semantic=float(sem_norm[i]),
                personal=float(pers_scores[i]) if pers_scores is not None else None,
                combined=float(final_scores[i]),
            )
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=index.doc_titles[i],
                    snippet=index.get_snippet(doc_id),
                    score=float(final_scores[i]),
                    scores_breakdown=breakdown,
                )
            )

        return results, timing_ms
