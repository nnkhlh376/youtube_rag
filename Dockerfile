FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --frozen --no-dev

COPY src/ ./src/

CMD ["uv", "run", "uvicorn", "src.youtube_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
