"""Plan-and-Execute: planeja todos os passos antes, executa um a um e só então responde.

Alternativa ao ReAct usada na comparação de arquiteturas. O executor é o mesmo grafo ReAct,
restrito a um passo por vez.
"""

from typing import Annotated, Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from agentic_rag.agent.prompts import SYSTEM_PROMPT
from agentic_rag.llm import get_chat_model
from agentic_rag.memory.store import UserContext
from agentic_rag.multiagent.prompts import PLANNER_PROMPT
from agentic_rag.multiagent.react import ReactState, build_react
from agentic_rag.tools.api_tool import (
    calculate_reimbursement,
    convert_currency,
    get_exchange_rate,
)
from agentic_rag.tools.rag_tool import search_policies


class Plan(BaseModel):
    """Plano de execução."""

    steps: list[str] = Field(min_length=1, max_length=4)


def merge_results(current: list[str] | None, new: list[str] | None) -> list[str]:
    """Acumula os resultados do plano; None zera, para o plano do turno seguinte."""
    return [] if new is None else [*(current or []), *new]


class PlanState(ReactState, total=False):
    plan: list[str]
    results: Annotated[list[str], merge_results]


def planejar(state: PlanState) -> dict[str, Any]:
    model = get_chat_model().with_structured_output(Plan)
    plan = model.invoke([SystemMessage(PLANNER_PROMPT), *state["messages"]])
    assert isinstance(plan, Plan)
    return {"plan": plan.steps, "results": None}


def responder(state: PlanState) -> dict[str, Any]:
    done = "\n\n".join(state.get("results", []))
    prompt = f"{SYSTEM_PROMPT}\n\nResultados já apurados para este pedido:\n{done}"
    return {"messages": [get_chat_model().invoke([SystemMessage(prompt), *state["messages"]])]}


def build_plan_execute(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    executor = build_react(
        "executor",
        "Execute só o passo pedido, usando as ferramentas, e devolva o resultado com a fonte. "
        "Use os resultados anteriores como entrada. Nunca responda de memória.",
        [search_policies, convert_currency, get_exchange_rate, calculate_reimbursement],
        checkpointer=False,
    )

    def executar(state: PlanState) -> dict[str, Any]:
        results = state.get("results", [])
        step = state["plan"][len(results)]
        task = f"Resultados anteriores:\n{chr(10).join(results) or '(nenhum)'}\n\nPasso: {step}"
        reply = executor.invoke({"messages": [HumanMessage(task)]})["messages"][-1]
        return {"results": [f"Passo: {step}\nResultado: {reply.text}"]}

    def pending(state: PlanState) -> str:
        return "executar" if len(state.get("results", [])) < len(state["plan"]) else "responder"

    graph = StateGraph(PlanState, context_schema=UserContext)
    graph.add_node("planejar", planejar)
    graph.add_node("executar", executar)
    graph.add_node("responder", responder)
    graph.add_edge(START, "planejar")
    graph.add_edge("planejar", "executar")
    graph.add_conditional_edges("executar", pending, ["executar", "responder"])
    graph.add_edge("responder", END)
    return graph.compile(name="vega_plan_execute", checkpointer=checkpointer)
