"""Test setup shared by every test file.

The tests must never talk to a real outside service. The project's own ``.env`` can hold a
real ``LANGSMITH_API_KEY``, and ``get_settings()`` loads it into the environment. Without this
guard, a test that turns tracing on (the SDK keeps that switch for the whole process) would make
every later traced step send a trace to the real LangSmith account and use up its quota.

An empty value is enough: ``load_dotenv`` never overrides a variable that is already set, and
the settings treat an empty key as "no key". The tracing tests set their own values (pointed at
a throwaway server on this machine) with ``monkeypatch``, which this fixture does not disturb.
"""

import os

import pytest

_KEYS = ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
_SWITCHES = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2")


def _forget_sdk_settings() -> None:
    """The SDK remembers environment lookups; make it read them again."""
    try:
        from langsmith import utils

        utils.get_env_var.cache_clear()
    except Exception:  # the SDK is optional and its internals may change
        pass


@pytest.fixture(autouse=True)
def no_real_tracing(monkeypatch):
    for name in _KEYS:
        monkeypatch.setenv(name, "")
    for name in _SWITCHES:
        monkeypatch.delenv(name, raising=False)
    _forget_sdk_settings()
    yield
    # Tracer turns the switch on by assigning os.environ directly; do not let it outlive a test.
    for name in _SWITCHES:
        os.environ.pop(name, None)
    _forget_sdk_settings()
