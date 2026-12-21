"""Primeira composição multiagente: supervisor com subgraphs (antes do redesenho).

Cada especialista é um subgraph usado direto como nó, no workflow sequencial
supervisor → especialista → supervisor. Fica no repositório porque é o "antes" da síntese
pattern-first: as limitações que motivaram `hierarchical.py` são reproduzíveis aqui.
"""

from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from agentic_rag.agent.prompts import SYSTEM_PROMPT
from agentic_rag.llm import get_chat_model
from agentic_rag.memory.store import UserContext
from agentic_rag.multiagent.react import ReactState
from agentic_rag.multiagent.specialists import ANALYST, RESEARCHER, build_specialist

MAX_HANDOFFS = 4

_PROMPT = """Você coordena dois agentes para responder a um colaborador:
- pesquisador: consulta políticas e documentos internos;
- analista: converte moeda e calcula o reembolsável, a partir de um limite já encontrado.
Escolha quem age agora, com uma instrução completa, ou "responder" quando já houver o necessário."""


class NextStep(BaseModel):
    """Próximo passo escolhido pelo supervisor."""

    next: Literal["pesquisador", "analista", "responder"]
    instruction: str = Field(description="Tarefa para o agente escolhido.")


class SupervisorState(ReactState, total=False):
    handoffs: int


def supervisor(
    state: SupervisorState,
) -> Command[Literal["pesquisador", "analista", "redigir"]]:
    handoffs = state.get("handoffs", 0)
    if handoffs >= MAX_HANDOFFS:
        return Command(goto="redigir")
    model = get_chat_model().with_structured_output(NextStep)
    step = model.invoke([SystemMessage(_PROMPT), *state["messages"]])
    assert isinstance(step, NextStep)
    if step.next == "responder":
        return Command(goto="redigir")
    # O handoff entra na conversa comum: é assim que o subgraph recebe a tarefa
    task = HumanMessage(step.instruction, name="supervisor")
    return Command(goto=step.next, update={"messages": [task], "handoffs": handoffs + 1})


def redigir(state: SupervisorState) -> dict[str, Any]:
    reply = get_chat_model().invoke(
        [
            SystemMessage(SYSTEM_PROMPT),
            *state["messages"],
            HumanMessage("Escreva a resposta final ao colaborador.", name="supervisor"),
        ]
    )
    return {"messages": [reply], "handoffs": 0}


def build_supervisor(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    graph = StateGraph(SupervisorState, context_schema=UserContext)
    graph.add_node("supervisor", supervisor)
    graph.add_node(RESEARCHER, build_specialist(RESEARCHER))
    graph.add_node(ANALYST, build_specialist(ANALYST))
    graph.add_node("redigir", redigir)
    graph.add_edge(START, "supervisor")
    graph.add_edge(RESEARCHER, "supervisor")
    graph.add_edge(ANALYST, "supervisor")
    graph.add_edge("redigir", END)
    return graph.compile(name="vega_supervisor", checkpointer=checkpointer)
