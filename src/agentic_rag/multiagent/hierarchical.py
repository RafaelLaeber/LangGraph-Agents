"""Versão final do Vega: sistema hierárquico com AgentTool, blackboard e consenso.

START → proteger → preparar_contexto → rotear → supervisor ⇄ tools (AgentTools, memória)
                                                    │          └→ aprovacao_humana (interrupt)
                                                    ▼
                    [verificador_fatos | auditor_fidelidade | conferente_valores]
                                                    ▼
                                   consenso → finalizar | supervisor (revisão) → END
"""

from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from agentic_rag.config import get_settings
from agentic_rag.guardrails.middleware import envelop_tool_result
from agentic_rag.guardrails.scope import CONFIDENTIAL_REPLY, is_prompt_extraction
from agentic_rag.guardrails.untrusted import wrap_untrusted
from agentic_rag.llm import get_chat_model
from agentic_rag.memory.store import UserContext
from agentic_rag.multiagent import verification
from agentic_rag.multiagent.agent_tool import AGENT_TOOLS
from agentic_rag.multiagent.history import prepare_history
from agentic_rag.multiagent.prompts import ROUTER_PROMPT, SUPERVISOR_PROMPT, today
from agentic_rag.multiagent.react import MAX_REASONING_STEPS, MEMORY_TOOLS, memories_block
from agentic_rag.multiagent.reimbursement import human_approval, solicitar_reembolso
from agentic_rag.multiagent.state import Route, VegaAnswer, VegaState, render_blackboard

VERIFIERS = ("verificador_fatos", "auditor_fidelidade", "conferente_valores")

HUMAN_FALLBACK = (
    "Não consegui confirmar esta resposta nos documentos com segurança suficiente, então prefiro "
    "não arriscar uma informação errada. Procure o Departamento de Pessoas e Cultura "
    "(pessoas@orbita.example) ou reformule a pergunta com mais detalhes."
)

_RESEARCH = AGENT_TOOLS["pesquisador_politicas"]
_ANALYSIS = AGENT_TOOLS["analista_despesas"]
# A rota decide quem o supervisor pode acionar. Além de encurtar o prompt, é um limite de
# autonomia: sem um pedido de registro, a tool que propõe reembolso nem existe para o modelo
ROUTE_TOOLS: dict[Route, Sequence[BaseTool]] = {
    "direto": MEMORY_TOOLS,
    "politicas": [_RESEARCH, *MEMORY_TOOLS],
    "despesas": [_RESEARCH, _ANALYSIS, *MEMORY_TOOLS],
    "solicitacao": [_RESEARCH, _ANALYSIS, solicitar_reembolso, *MEMORY_TOOLS],
}


class RouteDecision(BaseModel):
    """Decisão do roteador."""

    route: Route
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(description="Motivo em uma frase.")


def proteger(state: VegaState) -> Command[Literal["preparar_contexto", "__end__"]]:
    """Guardrail preemptivo: pedido de prompt recebe a recusa fixa, sem chamar o LLM."""
    question = verification.last_question(state)
    if is_prompt_extraction(question):
        result = VegaAnswer(answer=CONFIDENTIAL_REPLY, route="bloqueada", decision="bloqueada")
        return Command(
            goto="__end__",
            update={"messages": [AIMessage(CONFIDENTIAL_REPLY)], "result": result.model_dump()},
        )
    return Command(goto="preparar_contexto")


def preparar_contexto(state: VegaState) -> dict[str, Any]:
    """Enxuga o histórico e zera os canais do turno. O blackboard continua entre turnos."""
    return {
        **prepare_history(state),
        "turn_agents": [],
        "votes": None,
        "consensus": None,
        "feedback": "",
        "revisions": 0,
        "pending_request": None,
    }


def rotear(state: VegaState) -> dict[str, Any]:
    """Agent Router: o LLM classifica a intenção; na dúvida, abre a rota mais completa."""
    model = get_chat_model().with_structured_output(RouteDecision)
    recent = [m for m in state["messages"] if isinstance(m, HumanMessage | AIMessage) and m.text]
    decision = model.invoke([SystemMessage(ROUTER_PROMPT), *recent[-5:]])
    assert isinstance(decision, RouteDecision)
    route: Route = decision.route
    if decision.confidence < get_settings().router_min_confidence:
        # "despesas" e não "solicitacao": dúvida nunca amplia o poder de propor reembolso
        route = "despesas"
    return {"route": route, "route_confidence": decision.confidence}


def supervisor(state: VegaState, runtime: Runtime[UserContext]) -> dict[str, Any]:
    """Decide a próxima delegação ou escreve a resposta."""
    called = state.get("turn_agents", [])
    prompt = SUPERVISOR_PROMPT + today() + memories_block(runtime)
    if summary := state.get("summary"):
        prompt += f"\n\nResumo do início desta conversa:\n{summary}"
    if board := state["blackboard"]:
        text = wrap_untrusted(render_blackboard(board), "quadro")
        prompt += f"\n\nQuadro de evidências:\n{text}"
    if feedback := state.get("feedback"):
        prompt += (
            "\n\nSua resposta anterior foi reprovada na verificação. Corrija os problemas, "
            "delegando de novo se faltar evidência, e escreva a resposta completa sem mencionar "
            f"a verificação.\n{wrap_untrusted(feedback, 'verificacao')}"
        )
    model = get_chat_model()
    # Limite de delegações por turno: sem tools, o modelo é obrigado a concluir
    if len(called) < MAX_REASONING_STEPS:
        reply = model.bind_tools(ROUTE_TOOLS[state["route"]]).invoke(  # type: ignore[typeddict-item]
            [SystemMessage(prompt), *state["messages"]]
        )
    else:
        reply = model.invoke([SystemMessage(prompt), *state["messages"]])
    calls = [c["name"] for c in reply.tool_calls] if isinstance(reply, AIMessage) else []
    return {"messages": [reply], "turn_agents": [*called, *calls]}


def after_supervisor(state: VegaState) -> str | list[str]:
    """Tools, verificação em paralelo (fan-out) ou, na conversa direta, o fim."""
    if tools_condition(state) == "tools":  # type: ignore[arg-type]
        return "tools"
    # Conversa direta não afirma nada sobre a empresa: não há evidência a conferir
    return "finalizar" if state.get("route") == "direto" else list(VERIFIERS)


def after_tools(state: VegaState) -> str:
    return "aprovacao_humana" if state.get("pending_request") else "supervisor"


def after_consensus(state: VegaState) -> str:
    consensus = state.get("consensus")
    revise = consensus is not None and consensus["decision"] == "revisar"
    return "descartar_rascunho" if revise else "finalizar"


def descartar_rascunho(state: VegaState) -> dict[str, Any]:
    """Tira o rascunho reprovado do histórico; ele segue só no feedback ao supervisor."""
    return {"messages": [RemoveMessage(id=state["messages"][-1].id or "")]}


def finalizar(state: VegaState) -> dict[str, Any]:
    """Monta a saída estruturada; se o consenso escalou, troca a resposta pelo fallback humano."""
    last = state["messages"][-1]
    consensus = state.get("consensus")
    called = state.get("turn_agents", [])
    answer: str = last.text
    update: dict[str, Any] = {}
    if consensus and consensus["decision"] == "escalar":
        answer = HUMAN_FALLBACK
        decisions = [e for e in state["blackboard"] if e["kind"] == "decisao_humana"]
        # Uma decisão já gravada não pode sumir atrás do fallback
        if "solicitar_reembolso" in called and decisions:
            answer = decisions[-1]["claim"]
        update["messages"] = [AIMessage(answer, id=last.id)]
    sources = sorted(
        {
            source
            for entry in state["blackboard"]
            for source in entry["sources"]
            if source.split(" ")[0] in answer
        }
    )
    result = VegaAnswer(
        answer=answer,
        route=state.get("route", ""),
        sources=sources,
        agents=[name for name in dict.fromkeys(called) if name in AGENT_TOOLS],
        revisions=state.get("revisions", 0),
        decision=consensus["decision"] if consensus else "nao_verificada",
        score=consensus["score"] if consensus else None,
    )
    return {**update, "result": result.model_dump()}


def build_hierarchical(
    checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compila o grafo final do Vega."""
    graph = StateGraph(VegaState, context_schema=UserContext)
    graph.add_node("proteger", proteger)
    graph.add_node("preparar_contexto", preparar_contexto)
    graph.add_node("rotear", rotear)
    graph.add_node("supervisor", supervisor)
    all_tools = [*AGENT_TOOLS.values(), solicitar_reembolso, *MEMORY_TOOLS]
    graph.add_node("tools", ToolNode(all_tools, wrap_tool_call=envelop_tool_result))
    graph.add_node("aprovacao_humana", human_approval)
    graph.add_node("verificador_fatos", verification.verificador_fatos)
    graph.add_node("auditor_fidelidade", verification.auditor_fidelidade)
    graph.add_node("conferente_valores", verification.conferente_valores)
    graph.add_node("consenso", verification.consenso)
    graph.add_node("descartar_rascunho", descartar_rascunho)
    graph.add_node("finalizar", finalizar)

    graph.add_edge(START, "proteger")
    graph.add_edge("preparar_contexto", "rotear")
    graph.add_edge("rotear", "supervisor")
    graph.add_conditional_edges("supervisor", after_supervisor, ["tools", "finalizar", *VERIFIERS])
    graph.add_conditional_edges("tools", after_tools, ["aprovacao_humana", "supervisor"])
    graph.add_edge("aprovacao_humana", "supervisor")
    graph.add_edge(list(VERIFIERS), "consenso")  # espera os três votos
    graph.add_conditional_edges("consenso", after_consensus, ["descartar_rascunho", "finalizar"])
    graph.add_edge("descartar_rascunho", "supervisor")
    graph.add_edge("finalizar", END)
    return graph.compile(name="vega_multiagente", checkpointer=checkpointer, store=store)
