FROM python:3.12-slim
WORKDIR /srv
ENV FASTEMBED_CACHE_PATH=/models PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Bake the embedding model into the image so start-up needs no network.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}')"
COPY app ./app
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --retries=30 CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
# One worker on purpose: batching, cache and breaker state live in this process.
# Scale out with more replicas behind a load balancer (see README, "10x load").
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "75", "--log-level", "warning", "--workers", "1"]
