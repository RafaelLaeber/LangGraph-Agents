"""O mesmo componente em dois frameworks: supervisor que delega a dois agentes-ferramenta.

LangGraph × OpenAI Agents SDK, com o mesmo modelo, os mesmos prompts, as mesmas funções de dados e
as mesmas perguntas. Mede acerto (mesmas regras do dataset), latência, tokens e chamadas ao LLM.

Uso: python -m evals.compare_frameworks [--repeticoes 3]
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
import threading
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from agents import Agent, Runner, function_tool, set_default_openai_key, set_tracing_disabled
from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from agentic_rag.config import get_settings
from agentic_rag.multiagent.prompts import ANALYST_PROMPT, RESEARCHER_PROMPT
from agentic_rag.multiagent.react import build_react
from agentic_rag.multiagent.specialists import ANALYST, RESEARCHER, build_specialist
from agentic_rag.tools.api_tool import calculate_reimbursement as calc
from agentic_rag.tools.api_tool import convert_currency as convert
from agentic_rag.tools.rag_tool import search_policies as search
from evals.dataset import EXAMPLES
from evals.run import RESULTS

CASES = ("limite_vigente", "refeicao_dolar", "hotel_capital", "vinho", "so_cotacao")
PROMPT = (
    "Você responde a colaboradores sobre políticas de reembolso. Não conhece as políticas nem faz "
    "contas: delegue. Para calcular um reembolso, consulte antes o limite com o pesquisador e "
    "informe-o ao analista. Cite a fonte, mostre a conta e responda em português, direto."
)
RESEARCH_DESCRIPTION = "Consulta os documentos internos e devolve regras com a fonte."
ANALYSIS_DESCRIPTION = "Converte moeda e calcula o valor reembolsável com o limite informado."


# --- LangGraph ---------------------------------------------------------------------------------
@tool(description=RESEARCH_DESCRIPTION)
def pesquisador(tarefa: str) -> str:
    graph = build_specialist(RESEARCHER, checkpointer=False)
    return str(graph.invoke({"messages": [HumanMessage(tarefa)]})["messages"][-1].text)


@tool(description=ANALYSIS_DESCRIPTION)
def analista(tarefa: str) -> str:
    graph = build_specialist(ANALYST, checkpointer=False)
    return str(graph.invoke({"messages": [HumanMessage(tarefa)]})["messages"][-1].text)


class CallCounter(BaseCallbackHandler):
    def __init__(self) -> None:
        self.calls = 0

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self.calls += 1


def run_langgraph(question: str) -> tuple[str, int, int]:
    graph = build_react("supervisor", PROMPT, [pesquisador, analista])
    usage, counter = UsageMetadataCallbackHandler(), CallCounter()
    state = graph.invoke({"messages": [HumanMessage(question)]}, {"callbacks": [usage, counter]})
    tokens = sum(u["total_tokens"] for u in usage.usage_metadata.values())
    return state["messages"][-1].text, tokens, counter.calls


# --- OpenAI Agents SDK -------------------------------------------------------------------------
@function_tool
def search_policies(query: str) -> str:
    """Busca trechos nos documentos internos da empresa."""
    call = {"name": "search_policies", "args": {"query": query}, "id": "1", "type": "tool_call"}
    return str(search.invoke(call).content)


@function_tool
def convert_currency(amount: float, currency: str) -> str:
    """Converte um valor em moeda estrangeira (código ISO) para reais, pela cotação do dia."""
    return str(convert.invoke({"amount": amount, "currency": currency}))


@function_tool
def calculate_reimbursement(amount_brl: float, unit_limit_brl: float, units: int) -> str:
    """Aplica o limite por unidade (diária, refeição) a uma despesa em reais."""
    return str(
        calc.invoke({"amount_brl": amount_brl, "unit_limit_brl": unit_limit_brl, "units": units})
    )


def run_openai_agents(question: str) -> tuple[str, int, int]:
    model = get_settings().llm_model
    researcher = Agent(
        name="pesquisador", instructions=RESEARCHER_PROMPT, model=model, tools=[search_policies]
    )
    analyst = Agent(
        name="analista",
        instructions=ANALYST_PROMPT,
        model=model,
        tools=[convert_currency, calculate_reimbursement],
    )
    supervisor = Agent(
        name="supervisor",
        instructions=PROMPT,
        model=model,
        tools=[
            researcher.as_tool("pesquisador", RESEARCH_DESCRIPTION),
            analyst.as_tool("analista", ANALYSIS_DESCRIPTION),
        ],
    )
    # Um loop só para todas as threads: o SDK reaproveita o cliente HTTP entre execuções
    result = asyncio.run_coroutine_threadsafe(Runner.run(supervisor, question), LOOP).result()
    usage = result.context_wrapper.usage  # soma também os agentes chamados como ferramenta
    return str(result.final_output), usage.total_tokens, usage.requests


LOOP = asyncio.new_event_loop()
threading.Thread(target=LOOP.run_forever, daemon=True).start()
FRAMEWORKS = {"LangGraph": run_langgraph, "OpenAI Agents SDK": run_openai_agents}


def measure(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    framework, example = job
    started = time.perf_counter()
    answer, tokens, calls = FRAMEWORKS[framework](example["inputs"]["turns"][-1])
    expected = example["outputs"]
    return {
        "framework": framework,
        "caso": example["metadata"]["caso"],
        "acerto": all(re.search(p, answer) for p in expected["must"])
        and not any(re.search(p, answer) for p in expected["must_not"]),
        "segundos": round(time.perf_counter() - started, 2),
        "tokens": tokens,
        "chamadas_llm": calls,
        "resposta": answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeticoes", type=int, default=3)
    repeat = parser.parse_args().repeticoes
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
    # O tracing do SDK envia dados ao painel da OpenAI; aqui o registro é o JSON local
    set_tracing_disabled(True)
    key = get_settings().openai_api_key
    set_default_openai_key(key.get_secret_value(), use_for_tracing=False)
    examples = [e for e in EXAMPLES if e["metadata"]["caso"] in CASES]
    jobs = [(name, e) for _ in range(repeat) for e in examples for name in FRAMEWORKS]
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(measure, jobs))
    summary = {}
    for name in FRAMEWORKS:
        mine = [r for r in rows if r["framework"] == name]
        summary[name] = {
            "acertos": f"{sum(r['acerto'] for r in mine)}/{len(mine)}",
            "latencia_mediana_s": round(statistics.median(r["segundos"] for r in mine), 2),
            "tokens_medios": round(statistics.mean(r["tokens"] for r in mine)),
            "chamadas_llm_medias": round(statistics.mean(r["chamadas_llm"] for r in mine), 1),
        }
    payload = {"execucao": str(uuid.uuid4()), "resumo": summary, "linhas": rows}
    path = RESULTS / "frameworks.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
