# rag-scratch

A small RAG app. Upload PDFs, then ask questions and watch the answers stream in.
FastAPI, Postgres with pgvector, and Sarvam models through the OpenAI SDK.

There is no user authentication. Run it on localhost only.

## Quick start

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) (running)
and a Sarvam API key.

```sh
cp .env.example .env        # then set SARVAM_API_KEY
docker compose up -d --build
```

Open http://127.0.0.1:8000/chat and upload a PDF. API docs are at `/docs`.

```sh
docker compose logs -f app   # watch logs
docker compose up -d --build # apply code changes
docker compose down          # stop, keeping data
docker compose down -v       # stop and delete the database and uploads
```

## Logs and settings

The logs show each upload and question step by step, with counts, timings and the
distance of each chunk found (lower is closer). Set these in `.env`, then run
`docker compose up -d`:

| Setting | Default | Effect |
|---|---|---|
| `LOG_LEVEL` | `INFO` | `DEBUG` adds the start of each chunk, which puts document text in the logs |
| `LOG_SQL` | `false` | `true` prints every SQL statement, with values hidden |
| `SARVAM_CHAT_REASONING` | `none` | `low` turns reasoning on for chat answers. Long answers may then be cut off |

## How it works

```
Upload: PDF -> text (pdfplumber) -> chunks -> embeddings -> Postgres
Ask:    question -> embedding -> closest chunks -> chat model -> streamed answer
```

| Part | Used |
|---|---|
| Embeddings | `embeddinggemma-2` (768 numbers per chunk) |
| Answers | `sarvam-105b` |
| Vector search | pgvector, cosine distance |

Tick documents on the chat page to search or compare only those.

The text of your PDFs and your questions is sent to Sarvam. Do not upload documents
you are not allowed to share with it.

## Limits

- Scanned PDFs are not supported.
- Chunking works best on resumes with `Experience`-style headings and bullets. Other
  long text is split by size.
- Questions such as "my last upload" are not understood. Tick the documents instead.
- Switching the embedding model means uploading documents again.

## Develop without rebuilding

Needs [uv](https://docs.astral.sh/uv/). Run the database in Docker and the app on
your machine:

```sh
uv sync
docker compose up -d db
docker compose stop app      # frees port 8000
uv run fastapi dev
```

Test and lint:

```sh
uv run pytest        # database tests are skipped if Postgres is not running
uv run ruff check .
uv run ruff format .
```

## Command line

Ask about one PDF without the database:

```sh
uv run python -m scripts.ask --file path/to/file.pdf
```

The default file is `data/resume.pdf`. Add `--sources` to see the excerpts used. Each
question is answered on its own.

## Lab report extraction

The page at http://127.0.0.1:8000 is a separate feature. It reads test results from
lab report PDFs and checks them against the page text.

```sh
uv run python -m scripts.make_sample   # writes a made-up report to upload
```

Do not upload real patient reports until Sarvam's data terms are agreed.
