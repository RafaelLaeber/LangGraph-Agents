"""Gestão do histórico de mensagens: filtering, trimming e merging, nesta ordem."""

import logging
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately, get_buffer_string

from agentic_rag.agent.prompts import SUMMARY_PROMPT
from agentic_rag.config import get_settings
from agentic_rag.llm import get_chat_model

logger = logging.getLogger(__name__)


def _is_internal(message: AnyMessage) -> bool:
    return isinstance(message, ToolMessage) or (
        isinstance(message, AIMessage) and bool(message.tool_calls)
    )


def prepare_history(state: Any) -> dict[str, Any]:
    """Enxuga o histórico antes de um turno novo.

    1. Filtering: tira as chamadas de tool dos turnos já respondidos (o que elas acharam
       segue na resposta e, no sistema multiagente, no blackboard).
    2. Trimming: acima de `summary_trigger_tokens`, mantém só as mensagens mais recentes.
    3. Merging: as que saíram no passo 2 são fundidas em um resumo.
    """
    settings = get_settings()
    messages: list[AnyMessage] = state["messages"]
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    dropped = [m for m in messages[:last_human] if _is_internal(m)]
    kept = [m for m in messages if m not in dropped]
    update: dict[str, Any] = {}

    if count_tokens_approximately(kept) > settings.summary_trigger_tokens:
        recent = (
            trim_messages(
                kept,
                max_tokens=settings.summary_keep_tokens,
                token_counter=count_tokens_approximately,
                strategy="last",
                start_on="human",
            )
            or kept[-1:]
        )
        recent_ids = {m.id for m in recent}
        old = [m for m in kept if m.id not in recent_ids]
        text = get_buffer_string(old)
        if previous := state.get("summary"):
            text = f"Resumo anterior:\n{previous}\n\n{text}"
        update["summary"] = get_chat_model().invoke(SUMMARY_PROMPT.format(messages=text)).text
        dropped += old
        logger.info("Histórico resumido: %d mensagem(ns) fundidas", len(old))

    removals = [RemoveMessage(id=m.id) for m in dropped if m.id]
    return {**update, "messages": removals} if removals or update else {}
