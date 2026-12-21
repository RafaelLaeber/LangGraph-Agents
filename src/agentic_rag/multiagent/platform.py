"""Fábricas dos grafos para a LangGraph Platform (veja langgraph.json).

Sem checkpointer nem store: a plataforma injeta os dela e cuida de assistants, threads e runs.
"""

from typing import Any

from langgraph.graph.state import CompiledStateGraph

from agentic_rag.multiagent.hierarchical import build_hierarchical
from agentic_rag.multiagent.react import build_single_agent

Graph = CompiledStateGraph[Any, Any, Any, Any]


def vega() -> Graph:
    """Sistema multiagente completo."""
    return build_hierarchical()


def vega_react() -> Graph:
    """Agente único, para comparar no Studio."""
    return build_single_agent()
