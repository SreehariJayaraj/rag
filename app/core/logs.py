"""Send the app's logs to the terminal, or to `docker compose logs`."""

import logging

from app.core.config import settings


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    )
    # Only the "app" loggers, so libraries never dump request bodies at DEBUG.
    logger = logging.getLogger("app")
    logger.handlers = [handler]
    logger.setLevel(settings.log_level.upper())

    if settings.log_sql:
        sql = logging.getLogger("sqlalchemy.engine")
        sql.handlers = [handler]
        sql.setLevel(logging.INFO)
