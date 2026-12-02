# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Delta Escort AI Agent
# 单阶段构建：依赖不常变，放前面吃缓存；代码在后
# ---------------------------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# faiss 需要 libgomp；curl 用于 HEALTHCHECK
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY app.py pytest.ini ./
COPY agents ./agents
COPY api ./api
COPY config ./config
COPY db ./db
COPY services ./services
COPY mcp_server ./mcp_server
COPY web ./web

# 数据目录（SQLite 落盘），以非 root 运行
RUN mkdir -p /app/data \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
