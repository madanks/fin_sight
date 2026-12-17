import logging

from src.core import config
from src.utils.logging import get_logger, setup_logging


def test_setup_logging_sets_level_and_is_idempotent():
    root = logging.getLogger()
    before = len(root.handlers)
    setup_logging("DEBUG")
    setup_logging("WARNING")
    assert root.level == logging.WARNING
    assert len(root.handlers) <= before + 1  # handler added at most once
    assert get_logger("finsight.test").name == "finsight.test"


def test_get_settings_loads_real_config_and_is_cached(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    config.get_settings.cache_clear()
    first = config.get_settings()
    assert first.secrets.openai_api_key == "sk-from-env"
    assert config.get_settings() is first
    config.get_settings.cache_clear()
