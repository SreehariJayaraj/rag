import json
import logging
import time
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from openai import OpenAIError
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.db import get_session, local_user_id
from app.services import documents, rag
from app.services.reports import InvalidReport

router = APIRouter(tags=["documents"])
log = logging.getLogger(__name__)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[int] = Field(default=[], max_length=10)
    history: list[Turn] = Field(default=[], max_length=20)


DbSession = Annotated[Session, Depends(get_session)]


def current_user(session: DbSession) -> int:
    return local_user_id(session)


UserId = Annotated[int, Depends(current_user)]


@router.post("/documents", status_code=201)
def upload_document(
    file: UploadFile,
    session: DbSession,
    user_id: UserId,
) -> dict:
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
    try:
        return documents.add_document(
            session, user_id, file.filename or "document.pdf", data
        )
    except InvalidReport as error:
        raise HTTPException(422, str(error)) from error
    except OpenAIError as error:
        log.exception("Embedding failed")
        raise HTTPException(502, "Could not embed the file. Try again.") from error


@router.get("/documents")
def list_documents(session: DbSession, user_id: UserId) -> list[dict]:
    return documents.list_documents(session, user_id)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(
    document_id: int,
    session: DbSession,
    user_id: UserId,
) -> None:
    if not documents.delete_document(session, user_id, document_id):
        raise HTTPException(404, "No such document")


def _line(kind: str, value: object) -> str:
    return json.dumps({"type": kind, "value": value}) + "\n"


@router.post("/ask")
def ask(
    body: Question,
    session: DbSession,
    user_id: UserId,
) -> StreamingResponse:
    """Stream the answer as one JSON object per line."""
    # A follow-up such as "and before that?" needs the last question to search well.
    previous = [turn.content for turn in body.history if turn.role == "user"][-1:]
    log.info(
        "Question: %d chars, %d earlier turn(s), documents %s",
        len(body.question),
        len(body.history),
        body.document_ids or "all",
    )
    started = time.perf_counter()
    try:
        vector = rag.embed_question("\n".join([*previous, body.question]))
    except OpenAIError as error:
        log.exception("Embedding failed")
        raise HTTPException(502, "Could not reach Sarvam. Try again.") from error
    log.info("Question embedded in %.1fs", time.perf_counter() - started)
    sources = documents.search(session, user_id, vector, body.document_ids)
    history = [turn.model_dump() for turn in body.history[-6:]]

    def stream() -> Iterator[str]:
        yield _line("sources", sources)
        if not sources:
            yield _line("token", "There are no documents to search. Upload one first.")
            return
        excerpts = [
            f"From: {source['title']} (uploaded {source['uploaded_at']})\n"
            f"{source['text']}"
            for source in sources
        ]
        log.info("Asking %s with %d excerpt(s)", settings.sarvam_model, len(excerpts))
        called = time.perf_counter()
        length = 0
        try:
            for token in rag.stream_answer(body.question, excerpts, history):
                if not length:
                    waited = time.perf_counter() - called
                    log.info("First text after %.1fs", waited)
                length += len(token)
                yield _line("token", token)
            took = time.perf_counter() - called
            log.info("Answer done: %d chars in %.1fs", length, took)
        except rag.Truncated as error:
            log.warning("Answer cut off after %d chars: %s", length, error)
            yield _line("error", "The answer got too long. Ask something narrower.")
        except OpenAIError:
            log.exception("Answer failed")
            yield _line("error", "Could not reach Sarvam. Try again.")

    return StreamingResponse(stream(), media_type="application/x-ndjson")
