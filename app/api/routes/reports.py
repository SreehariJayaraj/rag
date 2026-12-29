from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile
from fastapi import Path as PathParam

from app.core.config import settings
from app.services import reports

router = APIRouter(prefix="/reports", tags=["reports"])


@router.post("", status_code=202)
def upload_report(file: UploadFile, tasks: BackgroundTasks) -> dict:
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
    try:
        report = reports.store(file.filename or "report.pdf", data)
    except reports.InvalidReport as error:
        raise HTTPException(422, str(error)) from error
    if report["status"] == "queued":
        tasks.add_task(reports.process, report["report_id"])
    return report


@router.get("")
def list_reports() -> list[dict]:
    return reports.list_reports()


@router.get("/{report_id}")
def get_report(report_id: str = PathParam(pattern="^[0-9a-f]{64}$")) -> dict:
    result = reports.get_result(report_id)
    if result is None:
        raise HTTPException(404, "This report has not been processed yet")
    return result
