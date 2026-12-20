FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BLOCKCHAIN_MCP_DATA_DIR=/data \
    BLOCKCHAIN_MCP_TRANSPORT=streamable-http \
    BLOCKCHAIN_MCP_HOST=0.0.0.0 \
    BLOCKCHAIN_MCP_AUTO_DOWNLOAD=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY skills ./skills

RUN pip install --no-cache-dir . && mkdir -p /data

EXPOSE 8000

CMD ["blockchain-research-mcp", "--transport", "streamable-http", "--host", "0.0.0.0"]
