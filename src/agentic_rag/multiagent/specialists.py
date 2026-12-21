"""Agentes especializados: cada um é um grafo ReAct próprio, com cartão A2A e tools privadas."""

import re
import uuid
from functools import lru_cache
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from agentic_rag.multiagent.a2a import A2ABus, AgentCard, AgentReply, AgentSkill
from agentic_rag.multiagent.prompts import ANALYST_PROMPT, RESEARCHER_PROMPT, today
from agentic_rag.multiagent.react import build_react
from agentic_rag.tools.api_tool import (
    calculate_reimbursement,
    convert_currency,
    get_exchange_rate,
)
from agentic_rag.tools.rag_tool import search_policies

VERSION = "3.0.0"
RESEARCHER = "pesquisador"
ANALYST = "analista"
LABELS = {RESEARCHER: "Pesquisador de políticas", ANALYST: "Analista de despesas"}

_SOURCE = re.compile(r"\[Fonte: ([^\]]+)\]")

CARDS = {
    RESEARCHER: AgentCard(
        name=LABELS[RESEARCHER],
        description="Encontra regras, limites e dados nos documentos internos, com a fonte.",
        url=f"/api/a2a/{RESEARCHER}",
        version=VERSION,
        skills=[
            AgentSkill(
                id="consultar_politicas",
                name="Consultar políticas",
                description="Busca semântica nos documentos vigentes da empresa.",
                tags=["rag", "politicas"],
                examples=["Qual o limite de reembolso de refeição em viagem?"],
            )
        ],
    ),
    ANALYST: AgentCard(
        name=LABELS[ANALYST],
        description="Converte moedas com a cotação do dia e aplica limites de reembolso.",
        url=f"/api/a2a/{ANALYST}",
        version=VERSION,
        skills=[
            AgentSkill(
                id="calcular_despesas",
                name="Calcular despesas",
                description="Câmbio e valor reembolsável, com aritmética decimal.",
                tags=["cambio", "calculo"],
                examples=["Converta 30 USD e aplique o limite de R$ 110,00 por refeição."],
            )
        ],
    ),
}


def build_specialist(agent_id: str, **options: Any) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Grafo de um especialista. O estado dele (mensagens, passos) é privado."""
    if agent_id == RESEARCHER:
        return build_react(RESEARCHER, RESEARCHER_PROMPT, [search_policies], **options)
    return build_react(
        ANALYST,
        lambda state, runtime: ANALYST_PROMPT + today(),
        [convert_currency, get_exchange_rate, calculate_reimbursement],
        **options,
    )


def _executor(agent_id: str) -> Any:
    # checkpointer=False: o especialista não herda o checkpointer de quem o chamou, e duas
    # tarefas paralelas não disputam o mesmo namespace
    graph = build_specialist(agent_id, checkpointer=False)

    def run(text: str) -> AgentReply:
        config: Any = {
            "run_name": agent_id,
            "tags": [f"agente:{agent_id}"],
            "configurable": {"thread_id": str(uuid.uuid4())},
        }
        messages = graph.invoke({"messages": [HumanMessage(text)]}, config)["messages"]
        raw = [m.text for m in messages if isinstance(m, ToolMessage)]
        evidence = "\n\n".join(raw)
        return AgentReply(
            text=messages[-1].text,
            data={
                "evidence": evidence,
                "sources": sorted(set(_SOURCE.findall(evidence))),
                "tools": [m.name for m in messages if isinstance(m, ToolMessage)],
            },
        )

    return run


@lru_cache  # Um barramento por processo, com os especialistas registrados
def get_bus() -> A2ABus:
    bus = A2ABus()
    for agent_id, card in CARDS.items():
        bus.register(agent_id, card, _executor(agent_id))
    return bus
