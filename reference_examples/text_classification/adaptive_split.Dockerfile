FROM ghcr.io/astral-sh/uv:0.12.13 AS uv
FROM node:22-bookworm

COPY --from=uv /uv /usr/local/bin/uv
RUN npm install -g @anthropic-ai/claude-code@2.1.303
ENV UV_PROJECT_ENVIRONMENT=/home/node/harness-venv UV_PYTHON=3.13
USER node
WORKDIR /home/node
COPY --chown=node:node pyproject.toml uv.lock ./
RUN uv sync --locked
