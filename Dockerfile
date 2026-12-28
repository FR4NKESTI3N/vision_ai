# One image for the api, the worker, the mock models and the benchmark.

FROM python:3.13.18-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first: this layer is reused until pyproject.toml or uv.lock
# changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra tools --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev --extra tools --no-editable


FROM python:3.13.18-slim-trixie
# /data belongs to the user, and a new named volume mounted there takes over the
# owner.
RUN useradd --uid 10001 --no-create-home ocr && install -d -o ocr -g ocr /data
COPY --from=build /app/.venv /app/.venv
COPY scripts /app/scripts
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OCR_HOST=0.0.0.0 \
    OCR_DATA_DIR=/data
WORKDIR /app
USER ocr
