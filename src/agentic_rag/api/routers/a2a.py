"""Agentes especializados expostos pelas convenções do protocolo A2A (JSON-RPC 2.0).

Mesmo barramento que o supervisor usa por dentro. Os cartões são públicos (só descrevem o que
cada agente faz); criar e consultar tarefas exige login, e cada usuário só vê as próprias.
"""

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field, ValidationError

from agentic_rag.api.deps import CurrentUser
from agentic_rag.api.docs import errors
from agentic_rag.multiagent.a2a import A2AMessage, AgentCapabilities, AgentCard
from agentic_rag.multiagent.specialists import VERSION, get_bus

router = APIRouter(prefix="/api/a2a", tags=["a2a"])
well_known = APIRouter(tags=["a2a"])

MAX_TEXT = 4000


class RpcRequest(BaseModel):
    """Chamada JSON-RPC: `message/send`, `tasks/get` ou `tasks/cancel`."""

    jsonrpc: str = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


def _absolute(card: AgentCard, request: Request) -> dict[str, Any]:
    """Cartão com a URL completa de quem está servindo a API."""
    url = str(request.base_url).rstrip("/") + card.url
    return card.model_copy(update={"url": url}).model_dump(by_alias=True)


@well_known.get("/.well-known/agent-card.json", summary="Cartão do Vega")
def system_card(request: Request) -> dict[str, Any]:
    """Cartão do sistema: as habilidades somadas dos especialistas."""
    card = AgentCard(
        name="Vega",
        description="Assistente interno: políticas da empresa e reembolso de despesas.",
        url="/api/a2a/pesquisador",
        version=VERSION,
        capabilities=AgentCapabilities(),
        skills=[skill for c in get_bus().cards().values() for skill in c.skills],
    )
    return _absolute(card, request)


@router.get("", summary="Descobrir agentes")
def discover(request: Request) -> list[dict[str, Any]]:
    """Cartões de todos os agentes especializados."""
    return [_absolute(card, request) for card in get_bus().cards().values()]


@router.get("/{agent_id}/.well-known/agent-card.json", summary="Cartão de um agente")
def agent_card(agent_id: str, request: Request) -> dict[str, Any]:
    card = get_bus().cards().get(agent_id)
    if card is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Agente não encontrado.")
    return _absolute(card, request)


@router.post("/{agent_id}", summary="Enviar ou acompanhar tarefa", responses=errors(401))
def rpc(agent_id: str, body: RpcRequest, user: CurrentUser) -> dict[str, Any]:
    """`message/send` devolve a tarefa na hora, em `submitted`; acompanhe com `tasks/get` até
    `completed`, `failed`, `canceled` ou `rejected`."""

    def error(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": body.id, "error": {"code": code, "message": message}}

    bus = get_bus()
    if body.method == "message/send":
        try:
            message = A2AMessage.model_validate(body.params.get("message"))
        except ValidationError:
            return error(-32602, "Parâmetros inválidos.")
        if len(message.text()) > MAX_TEXT:
            return error(-32602, f"Texto acima de {MAX_TEXT} caracteres.")
        task = bus.send(agent_id, message, owner=user.id)
    elif body.method in ("tasks/get", "tasks/cancel"):
        action = bus.get if body.method == "tasks/get" else bus.cancel
        found = action(str(body.params.get("id", "")), owner=user.id)
        if found is None:
            return error(-32001, "Tarefa não encontrada.")
        task = found
    else:
        return error(-32601, "Método não suportado.")
    result = task.model_dump(by_alias=True, exclude_none=True)
    return {"jsonrpc": "2.0", "id": body.id, "result": result}
