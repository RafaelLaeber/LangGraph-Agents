"""Assistants, threads e runs no servidor local da LangGraph Platform.

Antes, em outro terminal: uv run langgraph dev --no-browser
Uso: python -m evals.platform_demo
"""

import asyncio
import sys
from typing import Any

from langgraph_sdk import get_client
from langgraph_sdk.errors import APIStatusError


def ask(text: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}]}


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    client = get_client(url="http://127.0.0.1:2024")
    context: dict[str, Any] = {"user_id": "demo-plataforma"}

    assistant = await client.assistants.create(
        "vega", name="Vega financeiro", context=context, if_exists="do_nothing"
    )
    print(f"assistant: {assistant['name']} (grafo {assistant['graph_id']})")
    thread = await client.threads.create(metadata={"origem": "demo"})
    print(f"thread:    {thread['thread_id']}")

    # Double-texting: a 2ª mensagem chega com a 1ª ainda rodando
    target = (thread["thread_id"], assistant["assistant_id"])
    question = "Paguei 3 diárias de hotel em Recife por R$ 1.500,00. Registre meu reembolso."
    first = await client.runs.create(*target, input=ask(question), context=context)
    print(f"run 1:     {first['run_id']} ({first['status']})")
    try:
        await client.runs.create(
            *target, input=ask("e aí?"), context=context, multitask_strategy="reject"
        )
        print("run 2:     aceita (inesperado)")
    except APIStatusError as exc:
        print(
            f"run 2:     recusada com HTTP {exc.response.status_code} (multitask_strategy=reject)"
        )
    await client.runs.join(thread["thread_id"], first["run_id"])

    state = await client.threads.get_state(thread["thread_id"])
    status = (await client.threads.get(thread["thread_id"]))["status"]
    proposal = state["tasks"][0]["interrupts"][0]["value"]
    print(f"pausada:   thread {status}; proposta de R$ {proposal['amount_brl']:.2f}")

    final = await client.runs.wait(
        *target, command={"resume": {"action": "reject", "comment": "demo"}}, context=context
    )
    print(f"retomada:  {final['result']['answer']}")  # type: ignore[index, call-overload]
    for run in await client.runs.list(thread["thread_id"]):
        print(f"           run {run['run_id']}: {run['status']}")


if __name__ == "__main__":
    asyncio.run(main())
