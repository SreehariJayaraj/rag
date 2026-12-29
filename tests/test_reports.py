import io

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.main import app
from app.services import extraction
from scripts.make_sample import make_pdf

client = TestClient(app)


def blank_pdf(pages: int = 2) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def upload(data: bytes):
    return client.post(
        "/reports", files={"file": ("report.pdf", data, "application/pdf")}
    )


def reply(value: str = "11.2") -> dict:
    return {
        "observations": [
            {
                "test_name": "Haemoglobin",
                "value": value,
                "unit": "g/dL",
                "reference_range": "13.0 - 17.0",
                "source_line": "Haemoglobin 11.2 g/dL 13.0 - 17.0",
            }
        ],
        "notes": [],
    }


def run(monkeypatch, model) -> dict:
    monkeypatch.setattr(extraction, "call_model", model)
    report_id = upload(make_pdf()).json()["report_id"]
    return client.get(f"/reports/{report_id}").json()


def fail(text):
    raise extraction.ExtractionError("boom")


def test_upload_is_processed_and_listed():
    response = upload(blank_pdf())

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    listed = client.get("/reports").json()[0]
    assert listed["filename"] == "report.pdf"
    assert listed["status"] == "needs_review"


def test_same_file_is_processed_once():
    data = blank_pdf()
    upload(data)

    assert upload(data).json()["status"] == "duplicate"


def test_non_pdf_is_rejected():
    assert upload(b"hello").status_code == 422
    assert client.get("/reports").json() == []


def test_results_are_flagged(monkeypatch):
    result = run(monkeypatch, lambda text: reply())

    assert result["status"] == "ready"
    assert result["observations"][0]["flag"] == "low"


def test_value_not_on_the_page_needs_review(monkeypatch):
    result = run(monkeypatch, lambda text: reply(value="1.2"))

    assert result["status"] == "needs_review"
    assert result["observations"][0]["verified"] is False


def test_failed_report_can_be_retried(monkeypatch):
    assert run(monkeypatch, fail)["status"] == "failed"
    assert run(monkeypatch, lambda text: reply())["status"] == "ready"


@pytest.mark.parametrize(
    ("value", "reference", "flag"),
    [
        ("236", "< 200", "high"),
        ("48", "> 40", "normal"),
        ("1,50,000", "1,50,000 - 4,10,000", "normal"),
        ("Positive", "Negative", "unknown"),
    ],
)
def test_compute_flag(value, reference, flag):
    assert extraction.compute_flag(value, reference) == flag
