# ragkit — container image that runs the offline RAG eval / CLI.
FROM python:3.12-slim

# uv for fast, reproducible installs (pinned via uv.lock).
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

WORKDIR /app

# Install dependencies first (better layer caching), then the project.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY evals ./evals
RUN uv sync --frozen --no-dev

# Default to running the eval gate (fully offline, no key). Override the CMD to query, e.g.:
#   docker run --rm ragkit query "How are passwords stored by Northwind Labs?"
ENTRYPOINT ["uv", "run", "--no-dev", "ragkit"]
CMD ["eval"]
