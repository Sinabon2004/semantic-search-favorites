FROM python:3.11-slim

WORKDIR /app

# Установка uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Копирование файлов зависимостей
COPY pyproject.toml .
COPY semantic_search/ ./semantic_search/

# Установка зависимостей без dev-групп
RUN uv sync --no-dev --frozen || uv sync --no-dev

# Запуск сервиса
EXPOSE 8000
CMD ["uv", "run", "uvicorn", "semantic_search.app:app", "--host", "0.0.0.0", "--port", "8000"]
