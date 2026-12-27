"""Typed application settings.

Settings come from ``config.yaml``. Secrets come only from
environment variables, loaded from ``.env`` when present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.core.usage import Price

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class ConfigError(RuntimeError):
    """Raised when settings or required secrets are missing or invalid."""


@dataclass(frozen=True)
class LLMSettings:
    model: str
    temperature: float | None
    max_output_tokens: int
    timeout_seconds: float
    max_retries: int


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str
    dimensions: int


@dataclass(frozen=True)
class RAGSettings:
    knowledge_dir: Path
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_score: float


@dataclass(frozen=True)
class PineconeSettings:
    index_name: str
    cloud: str
    region: str
    metric: str


@dataclass(frozen=True)
class VectorStoreSettings:
    provider: str
    fallback: str | None
    pinecone: PineconeSettings
    numpy_index_dir: Path


@dataclass(frozen=True)
class MarketSettings:
    primary_provider: str
    backup_provider: str | None
    cache_ttl_minutes: int
    alpha_vantage_daily_limit: int


@dataclass(frozen=True)
class RouterSettings:
    min_confidence: float  # below this the router asks a clarifying question
    composite_confidence: float  # two agents run only at or above this
    max_agents: int  # most specialists one question may use
    history_turns: int  # recent chat messages the router sees (for follow-ups)
    model: str | None = None  # a cheaper model just for routing; None uses llm.model


@dataclass(frozen=True)
class ValidationSettings:
    max_query_chars: int


@dataclass(frozen=True)
class StorageSettings:
    data_dir: Path


@dataclass(frozen=True)
class McpSettings:
    enabled: bool  # the Market specialist reads prices through the MCP server
    start_timeout_seconds: float  # waiting for the server process to start and say hello
    call_timeout_seconds: float  # waiting for one tool call (a price lookup) to come back
    retry_after_seconds: float  # after a failure, use the direct tools this long before retrying
    assistant_tools: bool = True  # the server also offers ask_finsight and search_knowledge_base
    ask_per_minute: int = 12  # most ask_finsight questions a minute (each one costs a model call)


@dataclass(frozen=True)
class NewsSettings:
    max_items: int  # headlines given to the News specialist for one ticker


@dataclass(frozen=True)
class WorkflowSettings:
    checkpointer: str  # none | memory | sqlite: where each chat's graph state is saved


@dataclass(frozen=True)
class ObservabilitySettings:
    enabled: bool  # trace questions in LangSmith (also needs LANGSMITH_API_KEY)
    project: str  # the LangSmith project the traces appear in


@dataclass(frozen=True)
class AnswerCacheSettings:
    enabled: bool  # serve repeats of knowledge-base questions from saved answers
    ttl_hours: float  # a saved answer older than this is ignored
    max_entries: int  # oldest answers are dropped beyond this many


@dataclass(frozen=True)
class Secrets:
    openai_api_key: str | None = field(default=None, repr=False)
    pinecone_api_key: str | None = field(default=None, repr=False)
    alpha_vantage_api_key: str | None = field(default=None, repr=False)
    langsmith_api_key: str | None = field(default=None, repr=False)

    def require(self, name: str) -> str:
        """Return a secret or raise a clear error telling the user what to set."""
        value = getattr(self, name, None)
        if not value:
            env_name = name.upper()
            raise ConfigError(f"Missing {env_name}. Add it to your .env file (see .env.example).")
        return value


@dataclass(frozen=True)
class Settings:
    app_name: str
    version: str
    log_level: str
    llm: LLMSettings
    embeddings: EmbeddingSettings
    rag: RAGSettings
    vector_store: VectorStoreSettings
    market: MarketSettings
    router: RouterSettings
    validation: ValidationSettings
    storage: StorageSettings
    secrets: Secrets
    observability: ObservabilitySettings = ObservabilitySettings(False, "finsight")
    pricing: dict[str, Price] = field(default_factory=dict)  # list prices, dollars per 1M tokens
    answer_cache: AnswerCacheSettings = AnswerCacheSettings(False, 24, 500)
    mcp: McpSettings = McpSettings(False, 15.0, 30.0, 60.0, True, 12)
    news: NewsSettings = NewsSettings(5)
    workflow: WorkflowSettings = WorkflowSettings("none")


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"config.yaml is missing the '{key}' section.")
    return value


def build_settings(raw: dict[str, Any], env: dict[str, str] | None = None) -> Settings:
    """Build Settings from a parsed YAML dict and an environment mapping."""
    env = os.environ if env is None else env
    try:
        app, llm = _section(raw, "app"), _section(raw, "llm")
        emb, rag = _section(raw, "embeddings"), _section(raw, "rag")
        vs, market = _section(raw, "vector_store"), _section(raw, "market")
        val = _section(raw, "validation")
        router = raw.get("router") or {}
        storage = _section(raw, "storage")
        obs = raw.get("observability") or {}
        mcp = raw.get("mcp") or {}
        news = raw.get("news") or {}
        workflow = raw.get("workflow") or {}
        cache = ((raw.get("cache") or {}).get("answers")) or {}
        pricing = {
            str(model): Price(float(p["input"]), float(p.get("output", 0)))
            for model, p in (raw.get("pricing") or {}).items()
        }
        pc, fa = vs["pinecone"], vs["numpy"]

        settings = Settings(
            app_name=app["name"],
            version=str(app["version"]),
            log_level=str(app.get("log_level", "INFO")).upper(),
            llm=LLMSettings(
                model=llm["model"],
                temperature=llm.get("temperature"),
                max_output_tokens=int(llm["max_output_tokens"]),
                timeout_seconds=float(llm["timeout_seconds"]),
                max_retries=int(llm["max_retries"]),
            ),
            embeddings=EmbeddingSettings(emb["model"], int(emb["dimensions"])),
            rag=RAGSettings(
                knowledge_dir=PROJECT_ROOT / rag["knowledge_dir"],
                chunk_size=int(rag["chunk_size"]),
                chunk_overlap=int(rag["chunk_overlap"]),
                top_k=int(rag["top_k"]),
                min_score=float(rag["min_score"]),
            ),
            vector_store=VectorStoreSettings(
                provider=vs["provider"],
                fallback=vs.get("fallback"),
                pinecone=PineconeSettings(
                    index_name=pc["index_name"],
                    cloud=pc["cloud"],
                    region=pc["region"],
                    metric=pc["metric"],
                ),
                numpy_index_dir=PROJECT_ROOT / fa["index_dir"],
            ),
            market=MarketSettings(
                primary_provider=market["primary_provider"],
                backup_provider=market.get("backup_provider"),
                cache_ttl_minutes=int(market["cache_ttl_minutes"]),
                alpha_vantage_daily_limit=int(market["alpha_vantage_daily_limit"]),
            ),
            router=RouterSettings(
                min_confidence=float(router.get("min_confidence", 0.6)),
                composite_confidence=float(router.get("composite_confidence", 0.75)),
                max_agents=int(router.get("max_agents", 2)),
                history_turns=int(router.get("history_turns", 4)),
                model=router.get("model") or None,
            ),
            validation=ValidationSettings(int(val["max_query_chars"])),
            # FINSIGHT_DATA_DIR lets a deployment keep its data on a mounted volume.
            storage=StorageSettings(
                PROJECT_ROOT / (env.get("FINSIGHT_DATA_DIR") or storage["data_dir"])
            ),
            secrets=Secrets(
                openai_api_key=env.get("OPENAI_API_KEY") or None,
                pinecone_api_key=env.get("PINECONE_API_KEY") or None,
                alpha_vantage_api_key=env.get("ALPHA_VANTAGE_API_KEY") or None,
                langsmith_api_key=env.get("LANGSMITH_API_KEY") or None,
            ),
            observability=ObservabilitySettings(
                enabled=bool(obs.get("enabled", False)),
                project=str(obs.get("project") or "finsight"),
            ),
            pricing=pricing,
            answer_cache=AnswerCacheSettings(
                enabled=bool(cache.get("enabled", False)),
                ttl_hours=float(cache.get("ttl_hours", 24)),
                max_entries=int(cache.get("max_entries", 500)),
            ),
            news=NewsSettings(max_items=int(news.get("max_items", 5))),
            workflow=WorkflowSettings(checkpointer=str(workflow.get("checkpointer", "none"))),
            mcp=McpSettings(
                enabled=bool(mcp.get("enabled", False)),
                start_timeout_seconds=float(mcp.get("start_timeout_seconds", 15)),
                call_timeout_seconds=float(mcp.get("call_timeout_seconds", 30)),
                retry_after_seconds=float(mcp.get("retry_after_seconds", 60)),
                assistant_tools=bool(mcp.get("assistant_tools", True)),
                ask_per_minute=int(mcp.get("ask_per_minute", 12)),
            ),
        )
    except KeyError as exc:
        raise ConfigError(f"config.yaml is missing the key {exc}.") from exc

    r = settings.router
    if not (0 <= r.min_confidence <= r.composite_confidence <= 1) or r.max_agents < 1:
        raise ConfigError(
            "router: need 0 <= min_confidence <= composite_confidence <= 1 and max_agents >= 1."
        )
    m = settings.mcp
    if min(m.start_timeout_seconds, m.call_timeout_seconds, m.retry_after_seconds) <= 0:
        raise ConfigError("mcp: the timeouts and retry_after_seconds must be above zero.")
    if m.ask_per_minute < 1:
        raise ConfigError("mcp: ask_per_minute must be at least 1.")
    if settings.workflow.checkpointer not in ("none", "memory", "sqlite"):
        raise ConfigError("workflow: checkpointer must be none, memory or sqlite.")
    if not 1 <= settings.news.max_items <= 10:
        raise ConfigError("news: max_items must be between 1 and 10.")
    if settings.rag.chunk_overlap >= settings.rag.chunk_size:
        raise ConfigError("rag.chunk_overlap must be smaller than rag.chunk_size.")
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process (``get_settings.cache_clear()`` to reload)."""
    load_dotenv(PROJECT_ROOT / ".env")
    if not CONFIG_PATH.exists():
        raise ConfigError(f"Config file not found: {CONFIG_PATH}")
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return build_settings(raw)
