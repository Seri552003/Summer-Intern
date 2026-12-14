# Shared test setup for week1: the tests must not depend on the provider a
# developer picked in their .env (VLM_PROVIDER), so it is pinned to Groq here;
# tests for the Claude path select it explicitly.

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.fixture(autouse=True)
def _pin_vlm_provider(monkeypatch):
    try:
        import image_feature_extractor as ife
    except ImportError:          # groq / dotenv not installed: those tests skip anyway
        yield
        return
    monkeypatch.setattr(ife, "VLM_PROVIDER", "groq")
    monkeypatch.setattr(ife, "anthropic_client", None)
    yield
