"""Store PDFs, their chunks and vectors, and search them."""

import hashlib

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.db import Chunk, Document
from app.services import rag
from app.services.reports import InvalidReport, count_pages

BATCH = 32


def add_document(session: Session, user_id: int, title: str, data: bytes) -> dict:
    """Parse, chunk, embed and store a PDF. The same file is stored only once."""
    count_pages(data)
    sha256 = hashlib.sha256(data).hexdigest()
    existing = session.scalar(
        select(Document).where(Document.user_id == user_id, Document.sha256 == sha256)
    )
    if existing:
        return {"id": existing.id, "title": existing.title, "status": "duplicate"}

    chunks = rag.load_chunks(data)
    if not chunks:
        raise InvalidReport("No text found. Scanned PDFs are not supported yet")
    vectors = []
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start : start + BATCH]
        vectors += rag.embed([f"title: {title} | text: {text}" for text in batch])

    path = settings.data_dir / "documents" / f"{sha256}.pdf"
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
    path = settings.data_dir / "documents" / f"{document.sha256}.pdf"
    session.delete(document)
    session.commit()
    path.unlink(missing_ok=True)
    return True


def search(
    session: Session,
    user_id: int,
    vector: list[float],
    document_ids: list[int],
    limit: int = 8,
) -> list[dict]:
    """The closest chunks. Chosen documents each get their own share of the limit."""
    base = (
        select(Chunk.text, Document.id, Document.title, Document.uploaded_at)
        .join(Chunk.document)
        .where(
            Document.user_id == user_id,
            Chunk.embedding_model == settings.sarvam_embedding_model,
        )
        .order_by(Chunk.embedding.cosine_distance(vector))
    )
    if document_ids:
        share = max(3, limit // len(document_ids))
        statements = [
            base.where(Document.id == number).limit(share) for number in document_ids
        ]
    else:
        statements = [base.limit(limit)]

    return [
        {
            "text": row.text,
            "document_id": row.id,
            "title": row.title,
            "uploaded_at": row.uploaded_at.date().isoformat(),
        }
        for statement in statements
        for row in session.execute(statement)
    ]
