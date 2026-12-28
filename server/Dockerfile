# Build from the repo root: docker build -f server/Dockerfile .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY server ./server
WORKDIR /app/server
RUN uv sync --frozen --no-dev
ENV SGT_HOST=0.0.0.0 SGT_PORT=8000 SGT_DB=/data/sgtraffic.db
RUN useradd -m app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "sgtraffic-server"]
