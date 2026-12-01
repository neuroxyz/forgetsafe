FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 FORGETSAFE_HOME=/data

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[server,qdrant,pgvector]" \
    && useradd --system --uid 10001 forgetsafe \
    && mkdir /data && chown forgetsafe /data

USER forgetsafe
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=5s --timeout=3s --retries=10 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz').status==200 else 1)"
CMD ["uvicorn", "forgetsafe.server.api:create_app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8080"]
