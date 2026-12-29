"""Runs against the local Postgres, in its own database. Sarvam is faked."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.core import db
from app.main import app
from app.services import rag
from scripts.make_sample import make_pdf

SERVER = "postgresql+psycopg://rag:rag@127.0.0.1:5433"


@pytest.fixture
def client(monkeypatch):
    admin = create_engine(f"{SERVER}/rag", isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            connection.execute(text("DROP DATABASE IF EXISTS rag_test WITH (FORCE)"))
            connection.execute(text("CREATE DATABASE rag_test"))
    except OperationalError:
        pytest.skip("Postgres is not running")
    engine = create_engine(f"{SERVER}/rag_test")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(rag, "embed", lambda texts: [[1.0] * 768 for _ in texts])

    def answer(question, excerpts, history):
        yield from ["Hello ", "there"]

    monkeypatch.setattr(rag, "stream_answer", answer)
    with TestClient(app) as test_client:
        yield test_client
    engine.dispose()


def upload(client, name="a.pdf"):
    return client.post(
        "/documents", files={"file": (name, make_pdf(), "application/pdf")}
    )


def test_upload_is_stored_once(client):
    first = upload(client).json()

    assert first["status"] == "added"
    assert upload(client).json()["status"] == "duplicate"
    assert client.get("/documents").json()[0]["chunks"] >= 1
    with Session(db.engine) as session:
        assert session.query(db.Chunk).count() >= 1


def test_answer_is_streamed_with_sources(client):
    document_id = upload(client).json()["id"]

    response = client.post(
        "/ask", json={"question": "Hi?", "document_ids": [document_id]}
    )

    lines = response.text.strip().splitlines()
    assert '"sources"' in lines[0] and "a.pdf" in lines[0]
    assert len(lines) == 3


def test_delete_removes_the_chunks(client):
    document_id = upload(client).json()["id"]

    assert client.delete(f"/documents/{document_id}").status_code == 204
    with Session(db.engine) as session:
        assert session.query(db.Chunk).count() == 0
