"""Interface de linha de comando: conversa com o Vega mostrando a coordenação entre agentes.

Uso: python -m agentic_rag.cli [--usuario NOME] [--diretor] [--thread ID]
"""

import argparse
import logging
import sys
import uuid
import warnings
from collections.abc import Iterator

from agentic_rag.agent.agent import get_agent
from agentic_rag.config import get_settings, setup_langsmith
from agentic_rag.memory.store import UserContext
from agentic_rag.multiagent.reimbursement import Changes, HumanDecision
from agentic_rag.services.chat import (
    AgentEvent,
    AnswerEvent,
    ApprovalEvent,
    ChatEvent,
    ErrorEvent,
    ToolEvent,
    TurnConflictError,
    VerificationEvent,
    pending_approval,
    reserve_turn,
    resume_turn,
    run_turn,
)

DIM, BOLD, CYAN, GREEN, YELLOW, RED, OFF = (
    f"\033[{code}m" for code in ("2", "1", "36", "32", "33", "31", "0")
)
_STATUS = {"working": ("▶", CYAN), "completed": ("✔", GREEN), "failed": ("✖", RED)}


def _show(events: Iterator[ChatEvent]) -> dict | None:
    """Imprime os eventos conforme chegam. Devolve a proposta, se a execução pausou."""
    pending = None
    for event in events:
        match event:
            case ToolEvent():
                args = str(next(iter(event.args.values()), "")).replace("\n", " ")
                print(f"  {YELLOW}supervisor → {event.tool_name}{OFF} {DIM}{args[:110]}{OFF}")
            case AgentEvent():
                icon, color = _STATUS.get(event.status, ("·", DIM))
                print(
                    f"    {color}{icon} {event.label}: {event.status}{OFF} "
                    f"{DIM}(tarefa A2A {event.task_id[:8]}){OFF}"
                )
            case VerificationEvent():
                color = GREEN if event.decision == "aprovar" else RED
                print(f"  {BOLD}consenso {event.score:.2f} → {color}{event.decision}{OFF}")
                for vote in event.votes:
                    mark = f"{GREEN}sim{OFF}" if vote["approve"] else f"{RED}não{OFF}"
                    print(
                        f"    {mark} {vote['voter']} (peso {vote['weight']}) "
                        f"{DIM}{vote['reason']}{OFF}"
                    )
            case ApprovalEvent():
                pending = event.request
            case AnswerEvent():
                print(f"\n{BOLD}Vega:{OFF} {event.content}")
                if event.result:
                    keys = ("route", "agents", "sources", "revisions", "decision", "score")
                    summary = {k: event.result.get(k) for k in keys}
                    print(f"{DIM}{summary}{OFF}")
            case ErrorEvent():
                print(f"\n{RED}{event.message}{OFF}")
    return pending


def _ask_decision(request: dict) -> HumanDecision:
    """Checkpoint humano no terminal."""
    limit = request["limit_brl"]
    print(f"\n{YELLOW}{BOLD}⏸ APROVAÇÃO HUMANA NECESSÁRIA{OFF} (proposta {request['id']})")
    print(f"  Categoria: {request['category']}\n  Descrição: {request['description']}")
    print(f"  Valor:     R$ {request['amount_brl']:.2f}" + (f" (limite {limit})" if limit else ""))
    if request["requires_director"]:
        print(f"  {RED}Despesa acima da alçada: exige um diretor.{OFF}")
    for warning in request["warnings"]:
        print(f"  {RED}Atenção: {warning}{OFF}")
    while True:
        choice = input("[a]provar, [e]ditar ou [r]ejeitar? ").strip().lower()[:1]
        if choice == "a":
            return HumanDecision(action="approve")
        if choice == "r":
            return HumanDecision(action="reject", comment=input("Motivo (opcional): ").strip())
        if choice == "e":
            try:
                amount = float(input("Novo valor em R$: ").strip().replace(",", "."))
                return HumanDecision(action="edit", changes=Changes(amount_brl=amount))
            except ValueError:
                print("Valor inválido.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vega no terminal")
    parser.add_argument("--usuario", default="cli")
    parser.add_argument("--diretor", action="store_true", help="simula a alçada de diretor")
    parser.add_argument("--thread", help="retoma uma conversa, inclusive uma aprovação pendente")
    args = parser.parse_args()

    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    logging.basicConfig(level=logging.ERROR)
    warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
    tracing = setup_langsmith()
    settings = get_settings()
    agent = get_agent()
    context = UserContext(args.usuario, "diretor" if args.diretor else "colaborador")
    thread = args.thread or str(uuid.uuid4())
    mode = "offline (simulado)" if settings.vega_offline else settings.llm_model
    print(f"{BOLD}Vega multiagente{OFF} (digite 'sair' para encerrar)")
    print(
        f"{DIM}modelo: {mode} | vetores: {settings.resolved_vector_backend} | "
        f"LangSmith: {'ligado' if tracing else 'desligado'} | papel: {context.role}\n"
        f"thread: {thread}{OFF}"
    )
    request = pending_approval(agent, thread)
    try:
        while True:
            if request:
                decision = _ask_decision(request)
                reserve_turn(agent, thread, "resume")
                request = _show(resume_turn(agent, context, thread, decision, "cli"))
                continue
            question = input(f"\n{BOLD}Você:{OFF} ").strip()
            if question.lower() in ("sair", "exit", "quit"):
                break
            if question:
                reserve_turn(agent, thread, "message")
                request = _show(run_turn(agent, context, thread, question, "cli"))
    except (EOFError, KeyboardInterrupt):
        print(f"\nPara retomar: python -m agentic_rag.cli --thread {thread}")
    except TurnConflictError as exc:
        print(f"{RED}{exc}{OFF}")


if __name__ == "__main__":
    main()
