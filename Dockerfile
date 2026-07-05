FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /workspace
COPY pyproject.toml uv.lock /workspace/

RUN uv pip install --system --no-cache -r pyproject.toml

COPY src/experiment_utils.py src/preprocessing.py src/register_model.py src/training.py src/query_data.py /workspace/