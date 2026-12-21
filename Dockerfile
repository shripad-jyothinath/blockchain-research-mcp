FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BLOCKCHAIN_MCP_DATA_DIR=/data \
    BLOCKCHAIN_MCP_TRANSPORT=streamable-http \
    BLOCKCHAIN_MCP_HOST=0.0.0.0 \
    BLOCKCHAIN_MCP_AUTO_DOWNLOAD=0 \
    BLOCKCHAIN_MCP_FASTEMBED_CACHE_DIR=/opt/fastembed_cache

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY skills ./skills

RUN pip install --no-cache-dir . \
    && python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2', cache_dir='/opt/fastembed_cache')" \
    && chmod -R a+rX /opt/fastembed_cache \
    && mkdir -p /data

EXPOSE 8000

CMD ["blockchain-research-mcp", "--transport", "streamable-http", "--host", "0.0.0.0"]
