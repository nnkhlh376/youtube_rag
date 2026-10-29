"""Shared fixtures."""
from __future__ import annotations

import pytest

from src.youtube_rag.config import settings


@pytest.fixture(autouse=True)
def isolated_traces(tmp_path, monkeypatch):
    """Every test writes traces to its own temp file, never to data/traces.jsonl."""
    path = tmp_path / "traces.jsonl"
    monkeypatch.setattr(settings, "trace_path", str(path))
    return path
