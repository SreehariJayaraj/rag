from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.router import api_router
from app.core.config import settings
from app.core.db import init_db
from app.core.logs import setup_logging

STATIC = Path(__file__).parent / "static"
INDEX = STATIC / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    init_db()  # fails at startup if Postgres is not running
    yield


app = FastAPI(title=settings.app_name, debug=settings.debug, lifespan=lifespan)
app.include_router(api_router)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX)


@app.get("/chat", include_in_schema=False)
def chat() -> FileResponse:
    return FileResponse(STATIC / "chat.html")
