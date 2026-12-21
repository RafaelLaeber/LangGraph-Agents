"""Ciclo ReAct como StateGraph explícito: raciocinar ⇄ agir, com ToolNode e tools_condition.

É a unidade do sistema: o Vega de agente único (`build_single_agent`) e cada agente
especializado são instâncias deste mesmo grafo, com prompt e tools diferentes.
"""

from collections.abc import Callable, Sequence
from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from agentic_rag.agent.prompts import SYSTEM_PROMPT, format_memories
from agentic_rag.guardrails.middleware import envelop_tool_result
from agentic_rag.llm import get_chat_model
from agentic_rag.memory.store import UserContext, load_user_memories
from agentic_rag.multiagent.history import prepare_history
from agentic_rag.tools.api_tool import (
    calculate_reimbursement,
    convert_currency,
    get_exchange_rate,
)
from agentic_rag.tools.memory_tool import delete_memory, save_memory, update_memory
from agentic_rag.tools.rag_tool import search_policies

MAX_REASONING_STEPS = 8
STEP_LIMIT_REPLY = "Não consegui concluir dentro do limite de passos."
MEMORY_TOOLS: list[BaseTool] = [save_memory, update_memory, delete_memory]

PromptBuilder = Callable[["ReactState", Runtime[UserContext]], str]


class ReactState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    summary: NotRequired[str]
    steps: NotRequired[int]


def memories_block(runtime: Runtime[UserContext]) -> str:
    """Memória de longo prazo do colaborador, no formato do system prompt."""
    if not isinstance(runtime.store, BaseStore) or runtime.context is None:
        return ""
    return format_memories(load_user_memories(runtime.store, runtime.context.user_id))


def build_react(
    name: str,
    prompt: str | PromptBuilder,
    tools: Sequence[BaseTool],
    *,
    manage_history: bool = False,
    checkpointer: BaseCheckpointSaver | bool | None = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Monta o grafo ReAct: START → [historico] → raciocinar → (tools → raciocinar)* → END."""
    model = get_chat_model().bind_tools(tools)

    def raciocinar(state: ReactState, runtime: Runtime[UserContext]) -> dict[str, Any]:
        steps = state.get("steps", 0) + 1
        if steps > MAX_REASONING_STEPS:
            return {"messages": [AIMessage(STEP_LIMIT_REPLY)], "steps": 0}
        text = prompt if isinstance(prompt, str) else prompt(state, runtime)
        if summary := state.get("summary"):
            text += f"\n\nResumo do início desta conversa:\n{summary}"
        reply = model.invoke([SystemMessage(text), *state["messages"]])
        # Zera o contador ao responder, para o próximo turno da thread começar do zero
        done = isinstance(reply, AIMessage) and not reply.tool_calls
        return {"messages": [reply], "steps": 0 if done else steps}

    graph = StateGraph(ReactState, context_schema=UserContext)
    graph.add_node("raciocinar", raciocinar)
    graph.add_node("tools", ToolNode(tools, wrap_tool_call=envelop_tool_result))
    if manage_history:
        graph.add_node("historico", prepare_history)
        graph.add_edge(START, "historico")
        graph.add_edge("historico", "raciocinar")
    else:
        graph.add_edge(START, "raciocinar")
    graph.add_conditional_edges("raciocinar", tools_condition)  # tools ou END
    graph.add_edge("tools", "raciocinar")
    return graph.compile(name=name, checkpointer=checkpointer, store=store)


def build_single_agent(
    checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """O Vega da disciplina anterior (create_agent) reescrito como grafo explícito."""
    return build_react(
        "vega_react",
        lambda state, runtime: SYSTEM_PROMPT + memories_block(runtime),
        [
            search_policies,
            get_exchange_rate,
            convert_currency,
            calculate_reimbursement,
            *MEMORY_TOOLS,
        ],
        manage_history=True,
        checkpointer=checkpointer,
        store=store,
    )
