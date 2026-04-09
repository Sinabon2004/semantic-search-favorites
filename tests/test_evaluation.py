"""Тесты модуля метрик (evaluation.py)."""

import pytest
from semantic_search.evaluation import (
    QueryJudgment,
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
)


def test_ndcg_perfect():
    """nDCG=1.0 при идеальном ранжировании."""
    ranked = ["a", "b", "c"]
    relevant = {"a", "b"}
    assert ndcg_at_k(ranked, relevant, k=5) == pytest.approx(1.0)


def test_ndcg_worst():
    """nDCG=0 при нулевом пересечении."""
    ranked = ["x", "y"]
    relevant = {"a", "b"}
    assert ndcg_at_k(ranked, relevant, k=5) == pytest.approx(0.0)


def test_ndcg_partial():
    """nDCG < 1 при частичном пересечении не в идеальном порядке."""
    ranked = ["x", "a", "b"]
    relevant = {"a", "b"}
    score = ndcg_at_k(ranked, relevant, k=3)
    assert 0.0 < score < 1.0


def test_mrr_first():
    """MRR=1.0 когда релевантный на первом месте."""
    ranked = ["a", "b", "c"]
    relevant = {"a"}
    assert mrr_at_k(ranked, relevant, k=5) == pytest.approx(1.0)


def test_mrr_second():
    """MRR=0.5 когда релевантный на втором месте."""
    ranked = ["x", "a", "b"]
    relevant = {"a"}
    assert mrr_at_k(ranked, relevant, k=5) == pytest.approx(0.5)


def test_mrr_miss():
    """MRR=0.0 когда релевантный не в топ-K."""
    ranked = ["x", "y", "z"]
    relevant = {"a"}
    assert mrr_at_k(ranked, relevant, k=3) == pytest.approx(0.0)


def test_precision_at_k():
    """Precision@3 = 2/2 = 1.0."""
    ranked = ["a", "b", "x"]
    relevant = {"a", "b"}
    assert precision_at_k(ranked, relevant, k=3) == pytest.approx(1.0)


def test_precision_partial():
    """Precision@3 = 1/2 = 0.5."""
    ranked = ["a", "x", "y"]
    relevant = {"a", "b"}
    assert precision_at_k(ranked, relevant, k=3) == pytest.approx(0.5)


def test_evaluate_single_query():
    """evaluate() возвращает усреднённые метрики по набору запросов."""
    judgments = [
        QueryJudgment("q1", {"a", "b"}),
        QueryJudgment("q2", {"c"}),
    ]
    ranked = {
        "q1": ["a", "b", "x"],
        "q2": ["c", "y", "z"],
    }
    result = evaluate("bm25", judgments, ranked, k=5)
    assert result.method == "bm25"
    assert result.ndcg_at_k == pytest.approx(1.0)
    assert result.mrr_at_k == pytest.approx(1.0)
    assert result.precision_at_k == pytest.approx(1.0)
    assert "q1" in result.per_query
    assert "q2" in result.per_query
