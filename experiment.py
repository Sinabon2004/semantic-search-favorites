"""Вычислительный эксперимент: сравнение методов A, B, C.

Запуск:
    uv run python experiment.py

Результаты сохраняются в experiment_results/ (CSV + PNG-графики).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # без GUI

from semantic_search.embeddings import EmbeddingModel
from semantic_search.evaluation import EvalResult, QueryJudgment, evaluate
from semantic_search.indexer import Indexer
from semantic_search.models import Document
from semantic_search.searcher import HybridSearcher

# --------------------------------------------------------------------------- #
# Корпус избранного (25 документов по трём тематикам)
# --------------------------------------------------------------------------- #
CORPUS: list[dict] = [
    # Тематика 1: Семантический поиск
    {"id": "s1", "title": "Семантический поиск с трансформерами",
     "text": "Современные методы семантического поиска используют предобученные трансформеры для получения плотных векторных представлений. Cosine similarity между векторами запроса и документа позволяет ранжировать результаты по смысловой близости, а не по ключевым словам."},
    {"id": "s2", "title": "Sentence-BERT для поиска",
     "text": "Sentence-BERT является специализированной моделью на базе BERT, обученной на задаче Natural Language Inference. Bi-encoder архитектура позволяет вычислять эмбеддинги запроса и документов независимо, что обеспечивает эффективный поиск."},
    {"id": "s3", "title": "Гибридный поиск: BM25 и векторы",
     "text": "Гибридные методы поиска объединяют лексический канал BM25 с семантическим каналом на основе dense embeddings. Взвешенная сумма нормированных скоров позволяет сохранить точность на ключевых терминах и устойчивость к перефразировкам."},
    {"id": "s4", "title": "RAG: генерация с опорой на источники",
     "text": "Retrieval-Augmented Generation (RAG) сочетает этап поиска релевантных документов с генерацией ответа языковой моделью. Качество поиска напрямую влияет на точность генерируемого ответа и снижение галлюцинаций."},
    {"id": "s5", "title": "FAISS для приближённого поиска соседей",
     "text": "FAISS (Facebook AI Similarity Search) — библиотека для эффективного поиска ближайших соседей в пространстве высокой размерности. IndexFlatIP обеспечивает точный поиск, IndexIVFFlat — приближённый с ускорением на больших корпусах."},
    {"id": "s6", "title": "Персонализация поиска через профиль пользователя",
     "text": "Персонализированный поиск учитывает историю интересов пользователя. Вектор профиля строится как среднее эмбеддингов избранных документов и добавляется к итоговому скору с настраиваемым весом."},
    {"id": "s7", "title": "Multilingual-E5: мультиязычные эмбеддинги",
     "text": "Модель multilingual-E5 обучена на контрастивных парах на 100+ языках. Она поддерживает русский и английский контент в одном векторном пространстве, что особенно ценно для смешанных корпусов."},
    {"id": "s8", "title": "BM25: вероятностная модель релевантности",
     "text": "BM25 (Best Match 25) — вероятностная модель ранжирования на основе TF-IDF с нормировкой по длине документа. Параметры k1 и b контролируют насыщение частоты и нормировку длины."},

    # Тематика 2: Машинное обучение
    {"id": "m1", "title": "Трансформеры: архитектура внимания",
     "text": "Архитектура трансформера основана на механизме самовнимания (self-attention), позволяющем модели учитывать контекст каждого токена относительно всех остальных. BERT, GPT и их вариации являются представителями этого класса моделей."},
    {"id": "m2", "title": "Обучение языковых моделей",
     "text": "Предобучение языковых моделей на задаче masked language modeling позволяет получить богатые контекстуальные представления. Дообучение (fine-tuning) адаптирует модель к конкретной задаче с помощью небольшого набора размеченных данных."},
    {"id": "m3", "title": "Контрастивное обучение для эмбеддингов",
     "text": "Контрастивное обучение обучает модель сближать эмбеддинги схожих пар и отдалять различные. SimCSE и SBERT используют этот подход для получения качественных sentence embeddings без большой разметки."},
    {"id": "m4", "title": "Оценка качества моделей NLP",
     "text": "Для оценки моделей информационного поиска используются метрики nDCG@K, MRR@K и Precision@K. BEIR benchmark предоставляет стандартизированный набор задач и датасетов для сравнения ретриверов."},
    {"id": "m5", "title": "Векторизация текста: от TF-IDF к трансформерам",
     "text": "Эволюция методов векторизации прошла путь от разреженных bag-of-words и TF-IDF через word2vec и fastText к плотным контекстуальным эмбеддингам трансформеров. Каждый следующий метод лучше улавливает семантику, но требует больше ресурсов."},

    # Тематика 3: Python-разработка
    {"id": "p1", "title": "FastAPI для построения REST API",
     "text": "FastAPI — современный Python-фреймворк для построения REST API с автоматической генерацией OpenAPI документации. Pydantic обеспечивает типизацию и валидацию входных/выходных данных."},
    {"id": "p2", "title": "Pytest: тестирование Python-кода",
     "text": "Pytest — популярный фреймворк для тестирования Python-кода с поддержкой фикстур, параметризации и плагинов. Хорошее покрытие тестами обеспечивает надёжность и воспроизводимость результатов."},
    {"id": "p3", "title": "Docker для контейнеризации приложений",
     "text": "Docker позволяет упаковать приложение со всеми зависимостями в изолированный контейнер. Docker Compose облегчает оркестрацию многоконтейнерных приложений при разработке и тестировании."},
    {"id": "p4", "title": "GitHub Actions: CI/CD пайплайны",
     "text": "GitHub Actions позволяет автоматизировать запуск тестов, линтеров и деплоя при пуше в репозиторий. Workflow-файлы в YAML описывают шаги выполнения задач на виртуальных машинах GitHub."},
    {"id": "p5", "title": "asyncio и асинхронное программирование",
     "text": "asyncio предоставляет событийный цикл для асинхронного выполнения задач в Python. await и async позволяют писать неблокирующий код без потоков, что особенно полезно для I/O-bound задач."},
    {"id": "p6", "title": "Управление зависимостями: uv и pyproject.toml",
     "text": "uv — быстрый Python-пакетный менеджер на Rust. pyproject.toml стандартизирует описание зависимостей и метаданных проекта. uv.lock гарантирует воспроизводимость установки окружения."},
    {"id": "p7", "title": "numpy и векторные операции",
     "text": "numpy обеспечивает эффективные операции над многомерными массивами. Матричные операции, нормировка и косинусное сходство реализуются как векторизованные вычисления без Python-циклов."},

    # Смешанные (семантика + ML)
    {"id": "x1", "title": "Оценка ретриверов: BEIR и MTEB",
     "text": "BEIR (Benchmarking Information Retrieval) предоставляет 18 разнородных задач для оценки систем поиска. MTEB включает задачи на эмбеддинги, ретривал и классификацию для множества языков."},
    {"id": "x2", "title": "Chunking стратегии для длинных документов",
     "text": "Длинные документы требуют фрагментации перед векторизацией из-за ограничений контекстного окна трансформеров. Перекрывающиеся фрагменты позволяют не потерять информацию на границах, а агрегация через усреднение — получить единый вектор документа."},
    {"id": "x3", "title": "Reciprocal Rank Fusion",
     "text": "RRF (Reciprocal Rank Fusion) — метод объединения нескольких ранжированных списков без калибровки скоров. RRF нечувствителен к выбросам и хорошо работает при объединении лексических и семантических сигналов."},
    {"id": "x4", "title": "ruBERT и русскоязычные модели",
     "text": "ruBERT и ruSciBERT обучены на русскоязычных корпусах и показывают более высокое качество на русском языке по сравнению с мультиязычными моделями. ruSciBERT специализирован на научных текстах."},
    {"id": "x5", "title": "Избранное как персональная коллекция знаний",
     "text": "Пользовательское избранное представляет собой персональную коллекцию документов с явно выраженными интересами. Поиск по избранному отличается от поиска по открытому интернету: корпус мал, но семантически связан с интересами владельца."},
]

# --------------------------------------------------------------------------- #
# Запросы с разметкой релевантности
# --------------------------------------------------------------------------- #
JUDGMENTS: list[QueryJudgment] = [
    QueryJudgment(
        "семантический поиск по тексту",
        {"s1", "s2", "s3", "s7", "x5"},
    ),
    QueryJudgment(
        "векторные эмбеддинги трансформеры",
        {"s1", "s2", "m1", "m2", "m3", "x4"},
    ),
    QueryJudgment(
        "BM25 лексический поиск",
        {"s3", "s8", "x3"},
    ),
    QueryJudgment(
        "персонализация профиль пользователя",
        {"s6", "x5"},
    ),
    QueryJudgment(
        "FAISS приближённый поиск",
        {"s5", "s1"},
    ),
    QueryJudgment(
        "Python FastAPI REST",
        {"p1", "p2", "p6"},
    ),
    QueryJudgment(
        "Docker CI/CD автоматизация",
        {"p3", "p4"},
    ),
    QueryJudgment(
        "оценка качества метрики nDCG MRR",
        {"m4", "x1"},
    ),
    QueryJudgment(
        "гибридный поиск объединение каналов",
        {"s3", "x3", "s6"},
    ),
    QueryJudgment(
        "русскоязычные модели NLP",
        {"x4", "s7", "m1"},
    ),
]

# Профиль: документы о семантическом поиске (имитация интересов)
PROFILE_DOC_IDS = ["s1", "s2", "s3", "s6", "x5"]


def run_experiment(k: int = 5) -> pd.DataFrame:
    """Запустить эксперимент A/B/C и вернуть таблицу результатов.

    Args:
        k: Глубина ранжирования для метрик.

    Returns:
        DataFrame с метриками по каждому методу.
    """
    print("Загружаю модель эмбеддингов…")
    encoder = EmbeddingModel()
    indexer = Indexer(encoder)
    searcher = HybridSearcher(encoder)

    # Создаём объекты Document
    docs = [Document(id=d["id"], title=d["title"], text=d["text"]) for d in CORPUS]

    print(f"Индексирую {len(docs)} документов…")
    user_index = indexer.index("experiment_user", docs, profile_doc_ids=PROFILE_DOC_IDS)
    print(f"Индекс построен. Документов: {user_index.n_docs}, профиль: {len(PROFILE_DOC_IDS)} doc.")

    results_by_method: dict[str, EvalResult] = {}

    for method, alpha, gamma in [
        ("bm25",   1.0, 0.0),
        ("dense",  0.0, 0.0),
        ("hybrid", 0.5, 0.3),
    ]:
        print(f"Метод {method.upper()}: alpha={alpha}, gamma={gamma}")
        ranked_results: dict[str, list[str]] = {}
        for jmt in JUDGMENTS:
            res, _ = searcher.search(
                user_index, jmt.query, k=k, method=method, alpha=alpha, gamma=gamma
            )
            ranked_results[jmt.query] = [r.doc_id for r in res]

        eval_result = evaluate(method, JUDGMENTS, ranked_results, k=k)
        results_by_method[method] = eval_result
        print(
            f"  nDCG@{k}={eval_result.ndcg_at_k:.4f}  "
            f"MRR@{k}={eval_result.mrr_at_k:.4f}  "
            f"P@{k}={eval_result.precision_at_k:.4f}"
        )

    rows = []
    for method, er in results_by_method.items():
        rows.append({
            "Метод": method.upper(),
            f"nDCG@{k}": round(er.ndcg_at_k, 4),
            f"MRR@{k}": round(er.mrr_at_k, 4),
            f"Precision@{k}": round(er.precision_at_k, 4),
        })
    df = pd.DataFrame(rows)
    return df, results_by_method


def plot_results(df: pd.DataFrame, results: dict, k: int, out_dir: Path) -> None:
    """Сохранить графики результатов эксперимента."""
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = [f"nDCG@{k}", f"MRR@{k}", f"Precision@{k}"]
    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    # --- График 1: Сравнение методов по метрикам (grouped bar) ---
    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (row, color) in enumerate(zip(df.itertuples(), colors)):
        vals = [getattr(row, m.replace("@", "_").replace(".", "_")) if hasattr(row, m.replace("@", "_").replace(".", "_"))
                else df.loc[i, m] for m in metrics]
        vals = [df.loc[i, m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=row.Метод, color=color, alpha=0.85)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylabel("Значение метрики", fontsize=12)
    ax.set_title(f"Сравнение методов ранжирования (K={k})", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "fig1_methods_comparison.png", dpi=150)
    plt.close(fig)
    print(f"  → fig1_methods_comparison.png")

    # --- График 2: nDCG@K по каждому запросу (все три метода) ---
    queries_short = [f"Q{i+1}" for i in range(len(JUDGMENTS))]
    fig, ax = plt.subplots(figsize=(14, 5))
    for method, color in zip(["bm25", "dense", "hybrid"], colors):
        er = results[method]
        vals = [er.per_query[jmt.query]["ndcg"] for jmt in JUDGMENTS]
        ax.plot(queries_short, vals, marker="o", label=method.upper(), color=color, linewidth=2, markersize=7)

    ax.set_ylabel(f"nDCG@{k}", fontsize=12)
    ax.set_xlabel("Запрос", fontsize=12)
    ax.set_title(f"nDCG@{k} по запросам для каждого метода", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    # Добавим подписи запросов как аннотации
    query_labels = [jmt.query[:35] + "…" if len(jmt.query) > 35 else jmt.query for jmt in JUDGMENTS]
    ax.set_xticks(range(len(queries_short)))
    ax.set_xticklabels(queries_short, fontsize=10)
    # Tooltip-like text под каждым Q
    for i, label in enumerate(query_labels):
        ax.annotate(label, (queries_short[i], -0.05), rotation=25, ha="right", fontsize=7, color="gray",
                    xytext=(0, -30), textcoords="offset points")
    plt.tight_layout()
    fig.savefig(out_dir / "fig2_ndcg_per_query.png", dpi=150)
    plt.close(fig)
    print(f"  → fig2_ndcg_per_query.png")

    # --- График 3: Radar / Heatmap всех метрик по запросам (heatmap) ---
    metric_names = ["nDCG", "MRR", "Precision"]
    methods = ["bm25", "dense", "hybrid"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, method in zip(axes, methods):
        er = results[method]
        matrix = np.array([
            [er.per_query[jmt.query]["ndcg"] for jmt in JUDGMENTS],
            [er.per_query[jmt.query]["mrr"] for jmt in JUDGMENTS],
            [er.per_query[jmt.query]["precision"] for jmt in JUDGMENTS],
        ])
        im = ax.imshow(matrix, aspect="auto", cmap="YlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(JUDGMENTS)))
        ax.set_xticklabels(queries_short, fontsize=9)
        ax.set_yticks(range(3))
        ax.set_yticklabels(metric_names, fontsize=10)
        ax.set_title(f"Метод: {method.upper()}", fontsize=12, fontweight="bold")
        # Добавим значения в ячейки
        for i in range(3):
            for j in range(len(JUDGMENTS)):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="black" if matrix[i, j] < 0.7 else "white")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle("Метрики качества по запросам (heatmap)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_metrics_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"  → fig3_metrics_heatmap.png")


def main() -> None:
    out_dir = Path("experiment_results")
    K = 5

    print("=" * 60)
    print("Вычислительный эксперимент: методы A (BM25), B (Dense), C (Hybrid+Profile)")
    print(f"Корпус: {len(CORPUS)} документов, запросов: {len(JUDGMENTS)}, K={K}")
    print("=" * 60)

    df, results = run_experiment(k=K)

    # Сохранить таблицы
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "table1_main_results.csv", index=False, encoding="utf-8")
    print(f"\nТаблица 1. Основные результаты:\n{df.to_string(index=False)}")

    # Детализация по запросам
    rows_per_query = []
    for method_name, er in results.items():
        for jmt in JUDGMENTS:
            q = jmt.query
            rows_per_query.append({
                "Запрос": q,
                "Метод": method_name.upper(),
                f"nDCG@{K}": round(er.per_query[q]["ndcg"], 4),
                f"MRR@{K}": round(er.per_query[q]["mrr"], 4),
                f"Precision@{K}": round(er.per_query[q]["precision"], 4),
            })
    df2 = pd.DataFrame(rows_per_query)
    df2.to_csv(out_dir / "table2_per_query_results.csv", index=False, encoding="utf-8")
    print(f"\nТаблица 2 (детализация) сохранена в experiment_results/table2_per_query_results.csv")

    # Графики
    print("\nСохраняю графики…")
    plot_results(df, results, K, out_dir)

    # Сохранить JSON для отчёта
    summary = {
        "k": K,
        "corpus_size": len(CORPUS),
        "n_queries": len(JUDGMENTS),
        "results": [
            {
                "method": er.method,
                f"ndcg_at_{K}": er.ndcg_at_k,
                f"mrr_at_{K}": er.mrr_at_k,
                f"precision_at_{K}": er.precision_at_k,
            }
            for er in results.values()
        ],
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n✓ Эксперимент завершён. Результаты в experiment_results/")


if __name__ == "__main__":
    main()
