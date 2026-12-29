"""Store uploaded reports and their results on local disk."""

import hashlib
import io
import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.config import settings
from app.services import extraction

log = logging.getLogger(__name__)

# Reports being processed now, so the same file is not processed twice at once.
_active: set[str] = set()
_lock = threading.Lock()


class InvalidReport(ValueError):
    """The uploaded file is not an acceptable report."""


def count_pages(data: bytes) -> int:
    if not data.startswith(b"%PDF-"):
        raise InvalidReport("Not a PDF file")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise InvalidReport("Password-protected PDFs are not supported")
        pages = len(reader.pages)
    except PyPdfError as error:
        raise InvalidReport("The PDF could not be read") from error
    if not 1 <= pages <= settings.max_pages:
        raise InvalidReport(f"The PDF must have 1 to {settings.max_pages} pages")
    return pages


def _pdf_path(report_id: str) -> Path:
    return settings.data_dir / "reports" / f"{report_id}.pdf"


def _meta_path(report_id: str) -> Path:
    return settings.data_dir / "reports" / f"{report_id}.json"


def _result_path(report_id: str) -> Path:
    return settings.data_dir / "results" / f"{report_id}.json"


def _write(path: Path, data: bytes) -> None:
    """Write through a temporary file, so readers never see half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def store(filename: str, data: bytes) -> dict:
    """Save a report. Status "queued" means the caller should now process it."""
    pages = count_pages(data)
    report_id = hashlib.sha256(data).hexdigest()
    report = {"report_id": report_id, "filename": filename, "pages": pages}

    with _lock:
        result = get_result(report_id)
        # A failed or interrupted report can be uploaded again to retry it.
        if report_id in _active or (result and result["status"] != "failed"):
            return report | {"status": "duplicate"}

        _write(_pdf_path(report_id), data)
        meta = report | {"uploaded_at": datetime.now(UTC).isoformat()}
        _write(_meta_path(report_id), json.dumps(meta).encode())
        _result_path(report_id).unlink(missing_ok=True)
        _active.add(report_id)

    return report | {"status": "queued"}


def process(report_id: str) -> None:
    """Extract a stored report and save the result."""
    try:
        result = extraction.extract_report(_pdf_path(report_id).read_bytes())
    except Exception:
        log.exception("Report %s failed", report_id)
        result = {
            "status": "failed",
            "observations": [],
            "notes": [],
            "issues": ["Processing failed. See the server log."],
        }
    try:
        _write(_result_path(report_id), json.dumps(result).encode())
    finally:
        _active.discard(report_id)


def get_result(report_id: str) -> dict | None:
    try:
        return json.loads(_result_path(report_id).read_bytes())
    except FileNotFoundError:
        return None


def list_reports(limit: int = 50) -> list[dict]:
    paths = (settings.data_dir / "reports").glob("*.json")
    reports = [json.loads(path.read_bytes()) for path in paths]
    reports.sort(key=lambda report: report["uploaded_at"], reverse=True)

    for report in reports[:limit]:
        result = get_result(report["report_id"])
        report["status"] = result["status"] if result else "queued"
    return reports[:limit]
