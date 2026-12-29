"""Store PDFs, their chunks and vectors, and search them."""

import hashlib
import logging
import time
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.db import Chunk, Document
from app.services import rag
from app.services.reports import InvalidReport, count_pages

BATCH = 32
log = logging.getLogger(__name__)


def _path(sha256: str) -> Path:
    return settings.data_dir / "documents" / f"{sha256}.pdf"


def _preview(text: str) -> str:
    """The start of a chunk on one line, for DEBUG logs only."""
    return " ".join(text.split())[:100]


def add_document(session: Session, user_id: int, title: str, data: bytes) -> dict:
    """Parse, chunk, embed and store a PDF. The same file is stored only once."""
    started = time.perf_counter()
    log.info("Upload %r: %d KB", title, len(data) // 1024)
    pages = count_pages(data)
    sha256 = hashlib.sha256(data).hexdigest()
    log.info("1/4 checked: %d page(s), sha256 %s", pages, sha256[:12])
    existing = session.scalar(
        select(Document).where(Document.user_id == user_id, Document.sha256 == sha256)
    )
    if existing:
        log.info("Already stored as document %d, skipping", existing.id)
        return {"id": existing.id, "title": existing.title, "status": "duplicate"}

    chunks = rag.load_chunks(data)
    if not chunks:
        raise InvalidReport("No text found. Scanned PDFs are not supported yet")
    log.info("2/4 parsed and chunked: %d chunk(s)", len(chunks))
    for number, text in enumerate(chunks, start=1):
        log.debug("  chunk %d (%d chars): %s", number, len(text), _preview(text))
    vectors = []
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start : start + BATCH]
        called = time.perf_counter()
        vectors += rag.embed_documents(batch, title)
        log.info(
            "3/4 embedded %d/%d chunk(s) with %s in %.1fs",
            len(vectors),
            len(chunks),
            settings.sarvam_embedding_model,
            time.perf_counter() - called,
        )

    path = _path(sha256)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    document = Document(
        user_id=user_id,
        title=title,
        storage_path=str(path),
        sha256=sha256,
        chunks=[
            Chunk(
                text=text,
                embedding=vector,
                embedding_model=settings.sarvam_embedding_model,
            )
            for text, vector in zip(chunks, vectors, strict=True)
        ],
    )
    session.add(document)
    session.commit()
    log.info(
        "4/4 saved document %d in Postgres (total %.1fs)",
        document.id,
        time.perf_counter() - started,
    )
    return {"id": document.id, "title": title, "status": "added"}


def list_documents(session: Session, user_id: int) -> list[dict]:
    statement = (
        select(Document, func.count(Chunk.id))
        .outerjoin(Document.chunks)
        .where(Document.user_id == user_id)
        .group_by(Document.id)
        .order_by(Document.uploaded_at.desc())
    )
    return [
        {
            "id": document.id,
            "title": document.title,
            "uploaded_at": document.uploaded_at.isoformat(),
            "chunks": count,
        }
        for document, count in session.execute(statement)
    ]


def delete_document(session: Session, user_id: int, document_id: int) -> bool:
    document = session.get(Document, document_id)
    if document is None or document.user_id != user_id:
        return False
    path = _path(document.sha256)
    session.delete(document)
    session.commit()
    path.unlink(missing_ok=True)
    log.info("Deleted document %d and its chunks", document_id)
    return True


def search(
    session: Session,
    user_id: int,
    vector: list[float],
    document_ids: list[int],
    limit: int = 8,
) -> list[dict]:
    """The closest chunks. Chosen documents each get their own share of the limit."""
    distance = Chunk.embedding.cosine_distance(vector)
    base = (
        select(
            Chunk.text,
            Chunk.id.label("chunk_id"),
            Document.id,
            Document.title,
            Document.uploaded_at,
            distance.label("distance"),
        )
        .join(Chunk.document)
        .where(
            Document.user_id == user_id,
            Chunk.embedding_model == settings.sarvam_embedding_model,
        )
        .order_by(distance)
    )
    if document_ids:
        share = max(3, limit // len(document_ids))
        statements = [
            base.where(Document.id == number).limit(share) for number in document_ids
        ]
    else:
        statements = [base.limit(limit)]

    rows = [row for statement in statements for row in session.execute(statement)]
    log.info("Search returned %d chunk(s)", len(rows))
    for row in rows:
        log.info(
            "  chunk %d from document %d, distance %.3f",
            row.chunk_id,
            row.id,
            row.distance,
        )
        log.debug("    %s", _preview(row.text))
    return [
        {
            "text": row.text,
            "document_id": row.id,
            "title": row.title,
            "uploaded_at": row.uploaded_at.date().isoformat(),
        }
        for row in rows
    ]
