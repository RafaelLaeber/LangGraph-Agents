"""Estado compartilhado do grafo e contratos de dados entre os agentes."""

import uuid
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

BLACKBOARD_MAX_ENTRIES = 12

Route = Literal["direto", "politicas", "despesas", "solicitacao"]


class Entry(TypedDict):
    """Registro no blackboard. `evidence` traz o resultado bruto das tools do agente, para
    quem verifica conferir a fonte primária, e não só o que o agente disse que encontrou."""

    id: str
    author: str
    kind: Literal["politica", "calculo", "decisao_humana", "falha"]
    task: str
    claim: str
    evidence: str
    sources: list[str]
    task_id: str


class Vote(TypedDict):
    """Voto de um verificador. `approve=None` é abstenção (nada a verificar)."""

    voter: str
    approve: bool | None
    confidence: float
    weight: float
    reason: str


class Consensus(TypedDict):
    decision: Literal["aprovar", "revisar", "escalar"]
    score: float
    votes: list[Vote]


class RefundRequest(TypedDict):
    """Proposta de reembolso à espera de uma pessoa."""

    id: str
    category: str
    description: str
    expense_brl: float  # valor total gasto: é ele que define a alçada
    amount_brl: float  # valor a reembolsar
    limit_brl: float | None
    warnings: list[str]
    message_id: str
    tool_call_id: str


class VegaAnswer(BaseModel):
    """Saída estruturada do sistema: a resposta e como ela foi produzida."""

    answer: str
    route: str
    sources: list[str] = Field(default_factory=list)
    agents: list[str] = Field(default_factory=list)
    revisions: int = 0
    decision: str = "nao_verificada"
    score: float | None = None


def merge_blackboard(current: list[Entry] | None, new: list[Entry] | None) -> list[Entry]:
    """Reducer do blackboard: acrescenta, troca registros de mesmo id e guarda os últimos N.

    É o que permite dois agentes escreverem no quadro no mesmo passo sem se sobrescrever.
    """
    merged = {entry["id"]: entry for entry in [*(current or []), *(new or [])]}
    return list(merged.values())[-BLACKBOARD_MAX_ENTRIES:]


def merge_votes(current: list[Vote] | None, new: list[Vote] | None) -> list[Vote]:
    """Reducer dos votos paralelos; None limpa a rodada."""
    return [] if new is None else [*(current or []), *new]


class VegaState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    summary: NotRequired[str]
    blackboard: Annotated[list[Entry], merge_blackboard]
    # Canais do turno, zerados em `preparar_contexto`
    route: NotRequired[Route]
    route_confidence: NotRequired[float]
    turn_agents: NotRequired[list[str]]
    votes: Annotated[list[Vote], merge_votes]
    consensus: NotRequired[Consensus | None]
    feedback: NotRequired[str]
    revisions: NotRequired[int]
    pending_request: NotRequired[RefundRequest | None]
    result: NotRequired[dict[str, Any]]


def new_entry(author: str, kind: Any, task: str, claim: str, **extra: Any) -> Entry:
    return Entry(
        id=uuid.uuid4().hex[:8],
        author=author,
        kind=kind,
        task=task,
        claim=claim,
        evidence=extra.get("evidence", ""),
        sources=extra.get("sources", []),
        task_id=extra.get("task_id", ""),
    )


def render_blackboard(entries: list[Entry], *, evidence: bool = False) -> str:
    """Quadro em texto. Com `evidence`, inclui os resultados brutos das tools."""
    if not entries:
        return "(quadro vazio)"
    blocks = []
    for entry in entries:
        block = f"[{entry['id']}] {entry['author']} ({entry['kind']}): {entry['claim']}"
        if evidence and entry["evidence"]:
            block += f"\nEvidência bruta das ferramentas:\n{entry['evidence']}"
        blocks.append(block)
    return "\n\n".join(blocks)
