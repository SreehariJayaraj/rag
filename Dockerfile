FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY app ./app
ENV PATH="/srv/.venv/bin:$PATH"
RUN useradd --create-home appuser && mkdir /srv/data && chown appuser /srv/data
USER appuser
CMD ["fastapi", "run", "--host", "0.0.0.0", "--port", "8000"]
