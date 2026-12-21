"""AgentTool: um agente especializado inteiro exposto ao supervisor como uma ferramenta.

O supervisor só vê nome, descrição e resultado. Por baixo, a chamada vira uma tarefa A2A
vigiada pelo watchdog, e o resultado (com a evidência bruta) vai para o blackboard.
"""

from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.types import Command

from agentic_rag.guardrails.untrusted import wrap_untrusted
from agentic_rag.multiagent.specialists import ANALYST, LABELS, RESEARCHER, get_bus
from agentic_rag.multiagent.state import new_entry, render_blackboard
from agentic_rag.multiagent.watchdog import delegate


def _run_agent(
    agent_id: str, tool_name: str, kind: str, tarefa: str, runtime: ToolRuntime[Any, Any]
) -> Command[Any]:
    # O especialista lê o quadro antes de agir: é assim que o analista recebe o limite que o
    # pesquisador achou, inclusive em turnos anteriores
    board = [e for e in runtime.state.get("blackboard", []) if e["kind"] != "falha"]
    text = tarefa
    if board:
        text += "\n\nQuadro de evidências:\n" + wrap_untrusted(render_blackboard(board), "quadro")

    def on_status(task_id: str, status: str) -> None:
        runtime.stream_writer(
            {
                "event": "agent",
                "agent": agent_id,
                "label": LABELS[agent_id],
                "status": status,
                "task_id": task_id,
            }
        )

    configurable = (runtime.config or {}).get("configurable", {})
    outcome = delegate(
        get_bus(),
        agent_id,
        text,
        context_id=configurable.get("thread_id"),
        owner=runtime.context.user_id if runtime.context else "",
        on_status=on_status,
    )
    if outcome.task is None:
        tries = ", ".join(f"{a.outcome} em {a.seconds}s" for a in outcome.attempts)
        claim = f"{LABELS[agent_id]} indisponível após {len(outcome.attempts)} tentativa(s)"
        entry = new_entry(agent_id, "falha", tarefa, f"{claim} ({tries}).")
        content = f"{claim}. Informe ao colaborador o que não pôde ser verificado."
    else:
        parts = outcome.task.artifacts[0].parts
        claim, data = parts[0].text or "", parts[1].data or {}
        entry = new_entry(
            agent_id,
            kind,
            tarefa,
            claim,
            evidence=data["evidence"],
            sources=data["sources"],
            task_id=outcome.task.id,
        )
        content = claim
    return Command(
        update={
            "blackboard": [entry],
            "messages": [
                ToolMessage(
                    wrap_untrusted(content, tool_name),
                    tool_call_id=runtime.tool_call_id,
                    name=tool_name,
                )
            ],
        }
    )


@tool
def pesquisador_politicas(tarefa: str, runtime: ToolRuntime[Any, Any]) -> Command[Any]:
    """Delega ao pesquisador, que consulta os documentos internos e devolve regras com a fonte.

    Args:
        tarefa: O que descobrir, de forma completa e autocontida.
    """
    return _run_agent(RESEARCHER, "pesquisador_politicas", "politica", tarefa, runtime)


@tool
def analista_despesas(tarefa: str, runtime: ToolRuntime[Any, Any]) -> Command[Any]:
    """Delega ao analista, que converte moeda e calcula o valor reembolsável.

    Args:
        tarefa: Valores, moeda, quantidade e o limite da política, de forma autocontida.
    """
    return _run_agent(ANALYST, "analista_despesas", "calculo", tarefa, runtime)


AGENT_TOOLS: dict[str, BaseTool] = {
    "pesquisador_politicas": pesquisador_politicas,
    "analista_despesas": analista_despesas,
}
