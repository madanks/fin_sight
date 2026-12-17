from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from openai import APIConnectionError, AuthenticationError

from src.core.config import CONFIG_PATH, ConfigError, build_settings
from src.core.llm import LLMClient

try:  # the OpenAI SDK's HTTP library name differs between versions
    import httpx
except ImportError:  # pragma: no cover
    import httpx2 as httpx


def make_settings(**env):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["llm"]["max_retries"] = 3
    return build_settings(raw, env=env)


def reply(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, parsed=text))]
    )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    # Make retry waits instant so tests stay fast.
    import tenacity

    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda s: None)


def test_complete_returns_text_and_sends_model():
    fake = MagicMock()
    fake.chat.completions.create.return_value = reply("  hello  ")
    client = LLMClient(make_settings(), client=fake)
    assert client.complete([{"role": "user", "content": "hi"}]) == "hello"
    kwargs = fake.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-5.4-mini-2026-03-17"
    assert "temperature" not in kwargs  # null in config -> not sent


def test_temperature_sent_only_when_configured():
    settings = make_settings()
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["llm"]["temperature"] = 0.2
    fake = MagicMock()
    fake.chat.completions.create.return_value = reply("ok")
    LLMClient(build_settings(raw, env={}), client=fake).complete([])
    assert fake.chat.completions.create.call_args.kwargs["temperature"] == 0.2
    assert settings.llm.temperature is None


def test_retries_transient_errors_then_succeeds():
    fake = MagicMock()
    err = APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))
    fake.chat.completions.create.side_effect = [err, err, reply("ok")]
    assert LLMClient(make_settings(), client=fake).complete([]) == "ok"
    assert fake.chat.completions.create.call_count == 3


def test_gives_up_after_max_retries():
    fake = MagicMock()
    err = APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))
    fake.chat.completions.create.side_effect = err
    with pytest.raises(APIConnectionError):
        LLMClient(make_settings(), client=fake).complete([])
    assert fake.chat.completions.create.call_count == 3


def test_does_not_retry_auth_errors():
    fake = MagicMock()
    resp = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com"))
    fake.chat.completions.create.side_effect = AuthenticationError(
        "bad key", response=resp, body=None
    )
    with pytest.raises(AuthenticationError):
        LLMClient(make_settings(), client=fake).complete([])
    assert fake.chat.completions.create.call_count == 1


def test_structured_returns_parsed_object():
    fake = MagicMock()
    fake.chat.completions.parse.return_value = reply("PARSED")
    assert LLMClient(make_settings(), client=fake).complete_structured([], dict) == "PARSED"


def test_structured_raises_when_nothing_parsed():
    fake = MagicMock()
    fake.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))]
    )
    with pytest.raises(ValueError):
        LLMClient(make_settings(), client=fake).complete_structured([], dict)


def test_embed_returns_vectors_and_handles_empty():
    fake = MagicMock()
    fake.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2]), SimpleNamespace(embedding=[0.3, 0.4])]
    )
    client = LLMClient(make_settings(), client=fake)
    assert client.embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert client.embed([]) == []


def test_missing_key_raises_config_error_lazily():
    client = LLMClient(make_settings())  # constructing must not need a key
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        _ = client.client
