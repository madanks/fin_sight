import copy

import pytest
import yaml

from src.core.config import CONFIG_PATH, ConfigError, Secrets, build_settings


@pytest.fixture
def raw():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_real_config_loads(raw):
    s = build_settings(raw, env={})
    assert s.llm.model == raw["llm"]["model"]  # whatever model the config names
    assert s.llm.model
    assert s.embeddings.dimensions == 1536
    assert s.vector_store.provider == "pinecone"
    assert s.vector_store.fallback == "numpy"
    assert s.market.cache_ttl_minutes == 30


def test_secrets_come_from_env_only(raw):
    s = build_settings(raw, env={"OPENAI_API_KEY": "sk-test", "PINECONE_API_KEY": "pc-test"})
    assert s.secrets.openai_api_key == "sk-test"
    assert s.secrets.alpha_vantage_api_key is None


def test_secrets_are_hidden_in_repr():
    assert "sk-secret" not in repr(Secrets(openai_api_key="sk-secret"))


def test_require_missing_secret_gives_helpful_error():
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        Secrets().require("openai_api_key")


def test_missing_section_is_reported(raw):
    bad = copy.deepcopy(raw)
    del bad["llm"]
    with pytest.raises(ConfigError, match="llm"):
        build_settings(bad, env={})


def test_missing_key_is_reported(raw):
    bad = copy.deepcopy(raw)
    del bad["llm"]["model"]
    with pytest.raises(ConfigError, match="model"):
        build_settings(bad, env={})


def test_overlap_must_be_smaller_than_chunk(raw):
    bad = copy.deepcopy(raw)
    bad["rag"]["chunk_overlap"] = bad["rag"]["chunk_size"]
    with pytest.raises(ConfigError, match="overlap"):
        build_settings(bad, env={})


def test_the_data_dir_comes_from_the_config_unless_the_environment_overrides_it(raw):
    from src.core.config import PROJECT_ROOT

    assert build_settings(raw, env={}).storage.data_dir == PROJECT_ROOT / ".data"
    over = build_settings(raw, env={"FINSIGHT_DATA_DIR": "/data"})
    assert str(over.storage.data_dir) == "/data"  # an absolute path replaces the project path
    assert build_settings(raw, env={"FINSIGHT_DATA_DIR": ""}).storage.data_dir == (
        PROJECT_ROOT / ".data"
    )
