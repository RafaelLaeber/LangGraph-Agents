"""Testes em modo offline: sem rede, sem chaves e com bancos em pasta temporária."""

import os

os.environ["VEGA_OFFLINE"] = "true"
os.environ["LANGSMITH_TRACING"] = "false"

import pytest  # noqa: E402

from agentic_rag.config import get_settings  # noqa: E402

_DATABASES = ("memory", "checkpoints", "conversations", "users", "reimbursements")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for name in _DATABASES:
        monkeypatch.setenv(f"{name.upper()}_DB_PATH", str(tmp_path / f"{name}.sqlite"))
    monkeypatch.setenv("JWT_SECRET", "segredo-de-teste-com-mais-de-32-bytes!!")
    from agentic_rag.agent.agent import get_checkpointer
    from agentic_rag.memory.store import get_memory_store

    caches = (get_settings, get_checkpointer, get_memory_store)
    for cached in caches:
        cached.cache_clear()
    yield
    for cached in caches:
        cached.cache_clear()


@pytest.fixture
def agent():
    from agentic_rag.agent.agent import get_agent

    return get_agent()
