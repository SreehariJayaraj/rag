# rag-scratch

FastAPI backend for uploading lab reports. Design: `docs/system-design.md`.

The app has no user authentication yet. Run it on localhost only.

## Setup

```sh
uv sync
cp .env.example .env
```

Set `SARVAM_API_KEY` in `.env`.

## Docker

Runs the app and Postgres with pgvector. Set `SARVAM_API_KEY` in `.env` first.

```sh
brew install colima docker docker-compose   # first time only
colima start                                # again after a reboot
docker compose up -d --build
```

Chat page: http://127.0.0.1:8000/chat

`docker compose down` stops it and keeps the data. `docker compose down -v` also
deletes the database and uploads.

To run the app outside Docker, start only the database with
`docker compose up -d db`, then follow the steps below.

## Run

```sh
uv run fastapi dev
```

Upload page: http://127.0.0.1:8000, docs: http://127.0.0.1:8000/docs

Reports are saved in `data/reports/` and results in `data/results/`. Extraction runs
in the background of the API process. If the server stops while a report is `queued`,
upload the file again. A `failed` report can be retried the same way.

Make a synthetic report to upload: `uv run python -m scripts.make_sample`.

Extraction sends the page text to Sarvam. Do not upload real patient reports until
Sarvam's data terms are agreed (see `docs/system-design.md`). Scanned pages are not
read yet and are marked `needs_review`.

## Ask about a PDF

Put a PDF at `data/resume.pdf`, set `SARVAM_API_KEY`, then:

```sh
uv run python -m scripts.ask
```

The PDF is read and embedded once, then you can ask questions until you type `exit`.
Each question is answered on its own, without the earlier ones. Add `--sources` to see
the excerpts used.

This sends the PDF's text to Sarvam, for embeddings (`embeddinggemma-2`) and for
the answer (`sarvam-105b`). Chunking expects a resume with `–` bullets.

## Test and lint

```sh
uv run pytest
uv run ruff check .
uv run ruff format .
```
