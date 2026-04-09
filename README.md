# Semantic Search Favorites

**Подсистема семантического поиска по избранному контенту**  
НИР, направление «Прикладная информатика», 2025–2026  
Чесноков Артемий Павлович

[![CI](https://github.com/Sinabon2004/semantic-search-favorites/actions/workflows/ci.yml/badge.svg)](https://github.com/Sinabon2004/semantic-search-favorites/actions/workflows/ci.yml)

---

## Описание

Подсистема выполняет семантический поиск по персональной коллекции избранного контента пользователя. Реализованы три независимых метода ранжирования для экспериментального сравнения:

| Метод | Описание |
|---|---|
| **A — BM25** | Лексический baseline (Okapi BM25) |
| **B — Dense** | Семантический baseline (bi-encoder, cosine similarity) |
| **C — Hybrid + Profile** | Гибрид BM25 + Dense + персональный вектор интересов |

**Стек:** Python 3.11 · FastAPI · sentence-transformers (`intfloat/multilingual-e5-small`) · rank-bm25 · faiss-cpu · Pydantic v2

---

## Архитектура

```
POST /api/v1/index ──► Indexer
                           ├── BM25Okapi (rank-bm25)
                           ├── FAISS IndexFlatIP (faiss-cpu)
                           └── Profile vector (mean of profile doc embeddings)

POST /api/v1/search ──► HybridSearcher
                           ├── lex_score  = BM25(query, doc)
                           ├── sem_score  = cosine(q_vec, doc_vec)
                           ├── hyb_score  = α·lex + (1-α)·sem
                           └── final_score = (1-γ)·hyb + γ·personal
```

---

## Быстрый старт (локально)

### Требования
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (`pip install uv` или `curl -LsSf https://astral.sh/uv/install.sh | sh`)

### Установка и запуск

```bash
# 1. Клонировать репозиторий
git clone https://github.com/Sinabon2004/semantic-search-favorites.git
cd semantic-search-favorites

# 2. Установить зависимости
uv sync

# 3. Запустить сервис
uv run uvicorn semantic_search.app:app --reload --port 8000
```

Документация API доступна по адресу: http://localhost:8000/docs

### Запуск через Docker

```bash
docker build -t semantic-search .
docker run -p 8000:8000 semantic-search
```

---

## Примеры использования

### 1. Индексирование избранного

```bash
curl -X POST http://localhost:8000/api/v1/index \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "alice",
    "documents": [
      {"id": "d1", "title": "Семантический поиск", "text": "Методы поиска по смыслу с трансформерами.", "metadata": {}},
      {"id": "d2", "title": "BM25 алгоритм", "text": "Лексический поиск на основе TF-IDF.", "metadata": {}},
      {"id": "d3", "title": "FAISS индекс", "text": "Приближённый поиск ближайших соседей.", "metadata": {}}
    ],
    "profile_doc_ids": ["d1"]
  }'
```

Ответ:
```json
{"user_id": "alice", "indexed_count": 3, "profile_size": 1, "status": "ok"}
```

### 2. Поиск (гибридный метод)

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "alice",
    "query": "семантический поиск векторы",
    "k": 3,
    "method": "hybrid",
    "alpha": 0.5,
    "gamma": 0.3
  }'
```

Ответ (пример):
```json
{
  "query": "семантический поиск векторы",
  "method": "hybrid",
  "results": [
    {
      "doc_id": "d1",
      "title": "Семантический поиск",
      "snippet": "Методы поиска по смыслу с трансформерами.…",
      "score": 0.872,
      "scores_breakdown": {"bm25": 1.0, "semantic": 0.91, "personal": 0.85, "combined": 0.872}
    }
  ],
  "total_docs": 3,
  "timing_ms": 38.4
}
```

---

## Запуск тестов

```bash
uv sync --all-groups
uv run pytest tests/ -v
```

Тесты не загружают реальную модель — используют mock-энкодер с детерминированными векторами.

---

## Вычислительный эксперимент

```bash
# Запускает сравнение методов A/B/C на корпусе из 25 документов и 10 запросов
uv run python experiment.py
```

Результаты сохраняются в `experiment_results/`:
- `table1_main_results.csv` — основные метрики (nDCG@5, MRR@5, Precision@5)
- `table2_per_query_results.csv` — детализация по запросам
- `fig1_methods_comparison.png` — grouped bar chart
- `fig2_ndcg_per_query.png` — nDCG по каждому запросу
- `fig3_metrics_heatmap.png` — heatmap метрик

---

## Описание модели

Используется предобученная модель **`intfloat/multilingual-e5-small`**:
- Архитектура: Transformer (BERT-base), 12 слоёв, 117M параметров
- Размерность эмбеддинга: 384
- Языки: 100+ (включая русский и английский)
- Вход: `input_ids` + `attention_mask` формы `[batch, seq_len]`

Модель используется **без дообучения** (zero-shot) через sentence-transformers pipeline.

---

## Структура проекта

```
semantic_search/
├── __init__.py      — версия пакета
├── app.py           — FastAPI-приложение, endpoints
├── models.py        — Pydantic-схемы запросов/ответов
├── embeddings.py    — обёртка над sentence-transformers
├── indexer.py       — BM25 + FAISS индексирование, профиль
├── searcher.py      — методы A, B, C ранжирования
└── evaluation.py    — метрики nDCG@K, MRR@K, Precision@K

tests/
├── test_api.py        — интеграционные тесты API
├── test_indexer.py    — тесты индексирования
├── test_searcher.py   — тесты ранжирования
└── test_evaluation.py — тесты метрик

experiment.py   — вычислительный эксперимент A/B/C
Dockerfile      — контейнеризация
```

---

## Технические ограничения

- Максимальный размер корпуса: ~10 000 документов на CPU (IndexFlatIP)
- При пустом профиле персонализация отключается (γ = 0)
- Длинные документы фрагментируются: 256 символов, перекрытие 32 символа
- GPU не требуется; время индексации 25 документов ~5–15 с на CPU
