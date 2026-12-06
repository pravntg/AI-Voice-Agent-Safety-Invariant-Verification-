FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip==25.0.1 && \
    pip install --no-cache-dir -r requirements.txt

COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/
COPY pyproject.toml README.md SUBMISSION.md ./

RUN useradd --create-home appuser && mkdir -p /app/outputs && chown -R appuser:appuser /app
USER appuser

CMD ["sh", "-c", "python -m pytest -k 'not 100k' && python -m src.cli run --policy fintech --calls 100000 --seed 42"]
