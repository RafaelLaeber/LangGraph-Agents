"""Reembolsos decididos pelo usuário logado (trilha de auditoria)."""

from typing import Any

from fastapi import APIRouter

from agentic_rag.api.deps import CurrentUser
from agentic_rag.api.docs import errors
from agentic_rag.multiagent.reimbursement import list_reimbursements

router = APIRouter(prefix="/api/reimbursements", tags=["reimbursements"])


@router.get("", summary="Listar reembolsos", responses=errors(401))
def list_mine(user: CurrentUser) -> list[dict[str, Any]]:
    """Reembolsos do usuário, do mais novo ao mais antigo: valor proposto pelo sistema, valor
    decidido, status (`aprovado`, `aguardando_diretor` ou `rejeitado`), quem decidiu e quando."""
    return list_reimbursements(user.id)
