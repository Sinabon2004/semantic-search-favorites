"""Модуль вычислительного эксперимента.

Реализует метрики нформационного поиска:
- nDCG@K (Normalized Discounted Cumulative Gain);
- MRR@K  (Mean Reciprocal Rank);
- Precision@K.

Предназначен для сравнения методов A (BM25), B (Dense), C (Hybrid+Profile).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class QueryJudgment:
    """Разметка релевантности для одного запроса.

    Attributes:
        query: Текст запроса.
        relevant_doc_ids: Множество ID релевантных документов (ground truth).
    """

    query: str
    relevant_doc_ids: set[str]


@dataclass
class EvalResult:
    """Результаты оценки одного метода.

    Attributes:
        method: Название метода ('bm25', 'dense', 'hybrid').
        ndcg_at_k: nDCG@K, усреднённый по запросам.
        mrr_at_k: MRR@K, усреднённый по запросам.
        precision_at_k: Precision@K, усреднённый по запросам.
        k: Глубина ранжирования.
        per_query: Детализация по каждому запросу.
    """

    method: str
    ndcg_at_k: float
    mrr_at_k: float
    precision_at_k: float
    k: int
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)


def _dcg_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    """Discounted Cumulative Gain@K для одного запроса.

    Использует бинарную релевантность: 1 если релевантен, 0 иначе.

    Args:
        ranked_doc_ids: Ранжированный список ID документов.
        relevant: Множество ID релевантных документов.
        k: Глубина.

    Returns:
        Значение DCG@K.
    """
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    return dcg


def _ideal_dcg_at_k(relevant: set[str], k: int) -> float:
    """Идеальный DCG@K (когда все релевантные вверху).

    Args:
        relevant: Множество ID релевантных документов.
        k: Глубина.

    Returns:
        Значение IDCG@K.
    """
    ideal_len = min(len(relevant), k)
    return sum(1.0 / math.log2(r + 2) for r in range(ideal_len))


def ndcg_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    """nDCG@K для одного запроса.

    Args:
        ranked_doc_ids: Ранжированный список ID документов.
        relevant: Множество ID релевантных документов.
        k: Глубина.

    Returns:
        Значение nDCG@K в диапазоне [0, 1].
    """
    idcg = _ideal_dcg_at_k(relevant, k)
    if idcg == 0:
        return 0.0
    return _dcg_at_k(ranked_doc_ids, relevant, k) / idcg


def mrr_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    """MRR@K для одного запроса.

    Args:
        ranked_doc_ids: Ранжированный список ID документов.
        relevant: Множество ID релевантных документов.
        k: Глубина.

    Returns:
        Reciprocal Rank или 0, если нет релевантного в топ-K.
    """
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def precision_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    """Precision@K для одного запроса.

    Args:
        ranked_doc_ids: Ранжированный список ID документов.
        relevant: Множество ID релевантных документов.
        k: Глубина.

    Returns:
        Precision@K в диапазоне [0, 1].
    """
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in relevant)
    return hits / min(k, max(1, len(relevant)))


def evaluate(
    method: str,
    judgments: list[QueryJudgment],
    ranked_results: dict[str, list[str]],
    k: int = 5,
) -> EvalResult:
    """Вычислить метрики для одного метода по набору запросов.

    Args:
        method: Название метода.
        judgments: Список QueryJudgment с разметкой релевантности.
        ranked_results: Словарь query → ранжированный список doc_id.
        k: Глубина ранжирования для метрик.

    Returns:
        EvalResult с усреднёнными метриками.
    """
    ndcg_vals, mrr_vals, prec_vals = [], [], []
    per_query: dict[str, dict[str, float]] = {}

    for jmt in judgments:
        ranked = ranked_results.get(jmt.query, [])
        n = ndcg_at_k(ranked, jmt.relevant_doc_ids, k)
        m = mrr_at_k(ranked, jmt.relevant_doc_ids, k)
        p = precision_at_k(ranked, jmt.relevant_doc_ids, k)
        ndcg_vals.append(n)
        mrr_vals.append(m)
        prec_vals.append(p)
        per_query[jmt.query] = {"ndcg": n, "mrr": m, "precision": p}

    return EvalResult(
        method=method,
        ndcg_at_k=float(sum(ndcg_vals) / max(1, len(ndcg_vals))),
        mrr_at_k=float(sum(mrr_vals) / max(1, len(mrr_vals))),
        precision_at_k=float(sum(prec_vals) / max(1, len(prec_vals))),
        k=k,
        per_query=per_query,
    )
