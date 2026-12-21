"""Factory do agente do Vega: o sistema multiagente com memória de curto e longo prazo"""

import sqlite3
from functools import lru_cache
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from agentic_rag.config import get_settings
from agentic_rag.memory.store import UserContext, get_memory_store
from agentic_rag.multiagent.hierarchical import build_hierarchical

Agent = CompiledStateGraph[Any, UserContext, Any, Any]


@lru_cache  # Uma conexão por processo (o SqliteSaver serializa o acesso com um lock)
def get_checkpointer() -> SqliteSaver:
    """Abre (ou cria) o banco SQLite com os checkpoints das conversas."""
    path = get_settings().checkpoints_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
    saver.setup()  # cria as tabelas na primeira execução
    return saver


def get_agent() -> Agent:
    """Cria o sistema multiagente com persistência.

    - Curto prazo: o estado do grafo (mensagens, resumo, blackboard, aprovação pendente) em
      checkpoints no SQLite, por thread_id. Sobrevive a reinícios, inclusive no meio de uma
      aprovação humana.
    - Longo prazo: fatos sobre o colaborador no SQLite, por user_id
      (context=UserContext(user_id=...)).

    Returns:
        Grafo executável com invoke/stream.
    """
    return build_hierarchical(checkpointer=get_checkpointer(), store=get_memory_store())


def rollback_turn(agent: Agent, config: RunnableConfig, before: StateSnapshot) -> None:
    """Desfaz um turno que falhou no meio, voltando a conversa ao estado de `before`.

    Sem isso, o checkpoint pode ficar com a pergunta sem resposta ou com uma chamada de
    tool sem resultado, e a OpenAI recusa o próximo turno da conversa.

    Args:
        agent: Agente que executou o turno.
        config: Config do turno (com o thread_id).
        before: agent.get_state(config) lido antes de executar o turno.
    """
    if not before.values:  # conversa nova: não havia nada antes
        thread_id = config["configurable"]["thread_id"]
        agent.checkpointer.delete_thread(thread_id)  # type: ignore[union-attr]
        return
    # Cria um checkpoint a partir do anterior ao turno, que passa a ser o mais recente
    agent.update_state(before.config, None)
