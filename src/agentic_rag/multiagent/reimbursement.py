"""Reembolso: única ação do sistema com efeito fora da conversa. Só acontece com uma pessoa.

O agente propõe (`solicitar_reembolso`), o grafo pausa (`interrupt`) e a decisão volta por
`Command(resume=...)`. Quem autoriza é definido pelo servidor (UserContext.role), nunca pelo
modelo nem pelo corpo da requisição.
"""

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from typing import Any, Literal

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from agentic_rag.config import get_settings
from agentic_rag.memory.store import UserContext
from agentic_rag.multiagent.numbers import amounts_in
from agentic_rag.multiagent.state import RefundRequest, VegaState, new_entry

TOOL_NAME = "solicitar_reembolso"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reimbursements (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    amount_brl REAL NOT NULL,
    status TEXT NOT NULL,
    proposed_brl REAL NOT NULL,
    decided_by TEXT NOT NULL,
    decided_role TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '',
    decided_at TEXT NOT NULL
);
"""


class Changes(BaseModel):
    """Campos que a pessoa pode corrigir na proposta."""

    amount_brl: float | None = Field(default=None, gt=0, le=1_000_000)
    category: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, min_length=1, max_length=300)


class HumanDecision(BaseModel):
    """O que volta no resume."""

    action: Literal["approve", "edit", "reject"]
    changes: Changes = Changes()
    comment: str = Field(default="", max_length=300)


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    path = get_settings().reimbursements_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path))) as conn:
        conn.executescript(_SCHEMA)
        with conn:
            yield conn


def list_reimbursements(user_id: str) -> list[dict[str, Any]]:
    """Decisões registradas do colaborador (trilha de auditoria), da mais nova à mais antiga."""
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM reimbursements WHERE user_id = ? ORDER BY decided_at DESC", (user_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def delete_user_reimbursements(user_id: str) -> None:
    """Apaga os registros do colaborador (usado ao excluir a conta)."""
    with _connect() as conn:
        conn.execute("DELETE FROM reimbursements WHERE user_id = ?", (user_id,))


@tool
def solicitar_reembolso(
    categoria: str,
    descricao: str,
    valor_despesa_brl: float,
    valor_brl: float,
    runtime: ToolRuntime[Any, Any],
    limite_brl: float | None = None,
) -> Command[Any]:
    """Propõe o registro de um reembolso. Uma pessoa vai aprovar, editar ou rejeitar.

    Args:
        categoria: Categoria da política, ex.: "Refeição em viagem".
        descricao: O que foi gasto, onde e o valor original, em uma frase.
        valor_despesa_brl: Valor total gasto, em reais, antes de aplicar o limite.
        valor_brl: Valor reembolsável em reais, já com o limite aplicado.
        limite_brl: Limite total da política para esta despesa, se houver.
    """
    if not 0 < valor_brl <= 1_000_000:
        return _reply(runtime.tool_call_id, "Valor inválido. Nada foi proposto.")
    warnings = []
    board = runtime.state.get("blackboard", [])
    known = {v for e in board for v in amounts_in(e["evidence"])}
    if round(valor_brl, 2) not in known:
        warnings.append("O valor não aparece em nenhum cálculo ou documento consultado.")
    if limite_brl is not None and valor_brl > limite_brl:
        warnings.append("O valor proposto passa do limite da política.")
    if limite_brl is None:
        warnings.append("Nenhum limite da política foi informado para esta despesa.")
    message_id = str(uuid.uuid4())
    request = RefundRequest(
        id=uuid.uuid4().hex[:12],
        category=categoria[:80],
        description=descricao[:300],
        expense_brl=round(max(valor_despesa_brl, valor_brl), 2),
        amount_brl=round(valor_brl, 2),
        limit_brl=limite_brl,
        warnings=warnings,
        message_id=message_id,
        tool_call_id=runtime.tool_call_id or "",
    )
    return _reply(
        runtime.tool_call_id,
        "Proposta criada. Aguardando a decisão de uma pessoa.",
        message_id,
        pending_request=request,
    )


def _reply(
    call_id: str | None, text: str, message_id: str | None = None, **update: Any
) -> Command[Any]:
    message = ToolMessage(text, tool_call_id=call_id or "", name=TOOL_NAME, id=message_id)
    return Command(update={"messages": [message], **update})


def _needs_director(request: RefundRequest, amount: float) -> bool:
    """A política olha a despesa, não o reembolso: gastar R$ 900 com teto de R$ 700 conta."""
    return max(request["expense_brl"], amount) > get_settings().director_approval_brl


def approval_payload(request: RefundRequest) -> dict[str, Any]:
    """O que a pessoa vê para decidir (evento `approval` da API)."""
    return {
        "id": request["id"],
        "kind": "reembolso",
        "category": request["category"],
        "description": request["description"],
        "amount_brl": request["amount_brl"],
        "limit_brl": request["limit_brl"],
        "requires_director": _needs_director(request, request["amount_brl"]),
        "warnings": request["warnings"],
    }


def _register(
    request: RefundRequest, decision: HumanDecision, context: UserContext
) -> tuple[str, float]:
    """Aplica as edições, verifica a alçada e grava. O id da proposta torna a gravação única."""
    changes = decision.changes if decision.action == "edit" else Changes()
    amount = round(changes.amount_brl or request["amount_brl"], 2)
    if decision.action == "reject":
        status = "rejeitado"
    elif _needs_director(request, amount) and context.role != "diretor":
        status = "aguardando_diretor"  # quem respondeu não tem alçada para este valor
    else:
        status = "aprovado"
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO reimbursements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                request["id"],
                context.user_id,
                changes.category or request["category"],
                changes.description or request["description"],
                amount,
                status,
                request["amount_brl"],
                context.user_id,
                context.role,
                decision.comment,
                datetime.now(UTC).isoformat(),
            ),
        )
    return status, amount


def human_approval(state: VegaState, runtime: Runtime[UserContext]) -> dict[str, Any]:
    """Nó de aprovação: interrupt (pausa) → authorize (alçada) → resume (segue com a decisão).

    Fica em um nó só seu porque, na retomada, o LangGraph reexecuta o nó desde o início: se o
    interrupt estivesse dentro da tool, os agentes chamados em paralelo rodariam de novo.
    """
    request = state.get("pending_request")
    if request is None:
        return {}
    decision = HumanDecision.model_validate(interrupt(approval_payload(request)))
    status, amount = _register(request, decision, runtime.context or UserContext("anonimo"))
    claim = {
        "aprovado": f"Reembolso {request['id']} de R$ {amount:.2f} APROVADO e registrado.",
        "rejeitado": f"Reembolso {request['id']} REJEITADO pela pessoa. Nada será pago.",
        "aguardando_diretor": (
            f"Reembolso {request['id']} de R$ {amount:.2f} registrado como AGUARDANDO DIRETOR: "
            f"a despesa passa de R$ {get_settings().director_approval_brl:.2f} e precisa da "
            "aprovação da diretoria. Ainda NÃO está aprovado."
        ),
    }[status]
    if decision.action == "edit":
        claim += f" Valor proposto pelo sistema: R$ {request['amount_brl']:.2f}; editado."
    # Mesmo id: o add_messages troca o "aguardando" pelo resultado, sem mensagem a mais
    message = ToolMessage(
        claim, tool_call_id=request["tool_call_id"], name=TOOL_NAME, id=request["message_id"]
    )
    entry = new_entry("pessoa", "decisao_humana", request["description"], claim, evidence=claim)
    return {"messages": [message], "blackboard": [entry], "pending_request": None}
