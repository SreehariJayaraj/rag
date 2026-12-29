import os

import pytest

# Settings are validated on import. Tests never call Sarvam, so any key will do.
os.environ["SARVAM_API_KEY"] = "test-key"

from app.core.config import settings


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    return tmp_path
