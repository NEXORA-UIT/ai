"""No paid requests merely because a developer has a configured key."""

import pytest

from tests.providers.llm.conftest import require_cloud_opt_in


@pytest.mark.parametrize("flag", [None, "0", "true"])
def test_configured_key_does_not_enable_cloud_without_explicit_flag(monkeypatch, flag):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.delenv("RUN_CLOUD_TESTS", raising=False)
    if flag is not None:
        monkeypatch.setenv("RUN_CLOUD_TESTS", flag)
    with pytest.raises(pytest.skip.Exception):
        require_cloud_opt_in()


def test_explicit_flag_without_key_still_skips(monkeypatch):
    monkeypatch.setenv("RUN_CLOUD_TESTS", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(pytest.skip.Exception):
        require_cloud_opt_in()


def test_explicit_flag_and_key_allow_test_body(monkeypatch):
    monkeypatch.setenv("RUN_CLOUD_TESTS", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    assert require_cloud_opt_in() is None
