"""Lógica de um turno de conversa com o agente, sem dependência de framework web.

`run_turn` e `resume_turn` são geradores síncronos de eventos tipados: a API os converte em
SSE e a CLI os imprime, mas nada aqui conhece HTTP nem terminal.
"""

import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Literal, cast

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, StateSnapshot

from agentic_rag.agent.agent import Agent, rollback_turn
from agentic_rag.config import get_settings
from agentic_rag.memory.conversations import (
    load_conversation,
    save_turn,
    to_agent_messages,
)
from agentic_rag.memory.store import UserContext
from agentic_rag.multiagent.reimbursement import HumanDecision, list_reimbursements

logger = logging.getLogger(__name__)

ERROR_ANSWER = (
    "Não consegui responder agora por uma falha interna. Tente de novo em instantes; "
    "se o problema continuar, avise o time responsável pelo assistente."
)


@dataclass
class ChatEvent:
    """Evento de um turno. `name` é o tipo; os campos viram o `data` do evento."""

    name: ClassVar[str]

    def data(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConversationEvent(ChatEvent):
    name: ClassVar[str] = "conversation"
    id: str


@dataclass
class TokenEvent(ChatEvent):
    name: ClassVar[str] = "token"
    text: str


@dataclass
class ResetEvent(ChatEvent):
    name: ClassVar[str] = "reset"


@dataclass
class ToolEvent(ChatEvent):
    name: ClassVar[str] = "tool"
    # "tool_name" evita colidir com o ClassVar `name`; o JSON usa "name" (ver data())
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)

    def data(self) -> dict[str, Any]:
        return {"name": self.tool_name, "args": self.args}


@dataclass
class AgentEvent(ChatEvent):
    """Andamento de uma tarefa delegada a um agente especializado."""

    name: ClassVar[str] = "agent"
    agent: str
    label: str
    status: str
    task_id: str


@dataclass
class VerificationEvent(ChatEvent):
    """Resultado de uma rodada do consenso ponderado."""

    name: ClassVar[str] = "verification"
    decision: str
    score: float
    votes: list[dict[str, Any]]


@dataclass
class ApprovalEvent(ChatEvent):
    """Execução pausada à espera de uma pessoa."""

    name: ClassVar[str] = "approval"
    request: dict[str, Any]

    def data(self) -> dict[str, Any]:
        return self.request


@dataclass
class AnswerEvent(ChatEvent):
    name: ClassVar[str] = "answer"
    content: str
    tools: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)  # VegaAnswer


@dataclass
class ErrorEvent(ChatEvent):
    name: ClassVar[str] = "error"
    message: str


@dataclass
class DoneEvent(ChatEvent):
    name: ClassVar[str] = "done"


class TurnConflictError(Exception):
    """A conversa não pode receber isto agora; a mensagem pode ser mostrada ao usuário."""


class TurnGate:
    """Double-texting: no máximo uma execução por conversa.

    - reject (padrão): recusa a mensagem nova enquanto a anterior roda;
    - enqueue: espera a vez, até `_LEASE` segundos.

    Interromper ou reverter a execução em andamento foi descartado: ela pode estar gravando um
    reembolso que uma pessoa acabou de aprovar. Vale por processo.
    """

    _LEASE = 300.0  # uma vaga nunca liberada (cliente que sumiu antes de o stream começar) vence

    def __init__(self) -> None:
        self._busy: dict[str, float] = {}
        self._free = threading.Condition()

    def acquire(self, conversation_id: str) -> None:
        deadline = time.monotonic() + self._LEASE
        with self._free:
            while time.monotonic() - self._busy.get(conversation_id, -self._LEASE) < self._LEASE:
                if get_settings().double_texting == "reject":
                    raise TurnConflictError(
                        "Ainda estou respondendo à mensagem anterior. Aguarde e envie de novo."
                    )
                if not self._free.wait(max(0.0, deadline - time.monotonic())):
                    raise TurnConflictError("A resposta anterior está demorando. Tente de novo.")
            self._busy[conversation_id] = time.monotonic()

    def release(self, conversation_id: str) -> None:
        with self._free:
            self._busy.pop(conversation_id, None)
            self._free.notify_all()


turn_gate = TurnGate()


def _config(user_id: str, conversation_id: str, channel: str) -> RunnableConfig:
    return {
        "configurable": {"thread_id": conversation_id},
        "metadata": {
            "thread_id": conversation_id,
            "user_id": user_id,
            "llm_model": get_settings().llm_model,
        },
        "tags": [channel, "multiagente"],
    }


def pending_approval(agent: Agent, conversation_id: str) -> dict[str, Any] | None:
    """Proposta à espera de uma pessoa nesta conversa, se houver."""
    config: RunnableConfig = {"configurable": {"thread_id": conversation_id}}
    interrupts = agent.get_state(config).interrupts
    return dict(interrupts[0].value) if interrupts else None


def reserve_turn(agent: Agent, conversation_id: str, kind: Literal["message", "resume"]) -> None:
    """Garante a vez da conversa antes de abrir o stream. Quem reserva precisa rodar o turno,
    que libera a vaga ao terminar.

    Raises:
        TurnConflictError: Já há execução em andamento, ou a aprovação pendente não combina
            com o pedido.
    """
    turn_gate.acquire(conversation_id)
    waiting = pending_approval(agent, conversation_id) is not None
    if waiting == (kind == "resume"):
        return
    turn_gate.release(conversation_id)
    raise TurnConflictError(
        "Há um reembolso aguardando a sua decisão. Aprove, edite ou rejeite antes de continuar."
        if waiting
        else "Não há nada aguardando aprovação nesta conversa."
    )


def _rollback(agent: Agent, config: RunnableConfig, before: StateSnapshot | None) -> None:
    if before is None:  # falhou antes de ler o estado: nada a desfazer
        return
    try:
        rollback_turn(agent, config, before)
    except Exception:  # noqa: BLE001 - o turno já falhou; só registra
        thread_id = config["configurable"]["thread_id"]
        logger.exception("Falha ao desfazer o turno (thread %s)", thread_id)


def _stream(
    agent: Agent,
    graph_input: Any,
    config: RunnableConfig,
    context: UserContext,
    tools: list[dict[str, Any]],
) -> Iterator[ChatEvent]:
    """Traduz o stream do grafo em eventos. As tools chamadas são acrescentadas a `tools`."""
    # "messages": tokens do LLM; "updates": cada passo completo; "custom": andamento dos
    # agentes e votos, emitidos pelos próprios nós
    stream = cast(
        Iterator[tuple[str, Any]],
        agent.stream(
            graph_input,
            config,
            context=context,
            stream_mode=["messages", "updates", "custom"],
        ),
    )
    for mode, data in stream:
        if mode == "messages":
            chunk, meta = data
            # Só o supervisor fala com o colaborador: roteador, especialistas e verificadores
            # também chamam o LLM, e o texto deles é interno
            if (
                meta.get("langgraph_node") == "supervisor"
                and isinstance(chunk, AIMessageChunk)
                and (text := chunk.text)
            ):
                yield TokenEvent(text)
        elif mode == "custom":
            payload = dict(data)
            if payload.pop("event", None) == "agent":
                yield AgentEvent(**payload)
            else:
                yield VerificationEvent(**payload)
        elif "descartar_rascunho" in data:
            yield ResetEvent()  # rascunho reprovado: o supervisor vai escrever outro
        elif isinstance(step := data.get("supervisor"), dict):
            for message in step.get("messages", []):
                if isinstance(message, AIMessage) and message.tool_calls:
                    # Texto que veio antes de uma chamada de tool não é a resposta
                    yield ResetEvent()
                    for call in message.tool_calls:
                        call_args = dict(call["args"])
                        tools.append({"name": call["name"], "args": call_args})
                        yield ToolEvent(call["name"], call_args)


def _finish(
    agent: Agent,
    config: RunnableConfig,
    context: UserContext,
    question: str,
    tools: list[dict[str, Any]],
) -> ChatEvent:
    """Grava o turno no histórico e devolve o evento final: resposta ou pedido de aprovação."""
    conversation_id = config["configurable"]["thread_id"]
    state = agent.get_state(config)
    if state.interrupts:
        request = dict(state.interrupts[0].value)
        notice = (
            f"Preparei o reembolso de R$ {request['amount_brl']:.2f} ({request['category']}). "
            "Ele só será registrado depois da sua decisão."
        )
        # Gravado já, para a conversa poder ser reaberta com a aprovação pendente
        save_turn(context.user_id, conversation_id, question, notice, tools)
        return ApprovalEvent(request)
    result = state.values["result"]
    save_turn(context.user_id, conversation_id, question, result["answer"], tools)
    return AnswerEvent(result["answer"], tools, result)


def run_turn(
    agent: Agent,
    context: UserContext,
    conversation_id: str,
    question: str,
    channel: str = "api",
) -> Iterator[ChatEvent]:
    """Executa um turno do agente em streaming. Exige `reserve_turn` antes.

    Em sucesso, grava pergunta e resposta juntas no histórico (antes do `AnswerEvent`). Se o
    grafo pausar para aprovação, termina com `ApprovalEvent`. Em falha, desfaz o checkpoint e
    emite `ErrorEvent`: o turno não entra no histórico.
    Sempre começa com `ConversationEvent` e termina com `DoneEvent`.
    """
    config = _config(context.user_id, conversation_id, channel)
    tools: list[dict[str, Any]] = []
    before: StateSnapshot | None = None
    try:
        yield ConversationEvent(conversation_id)
        # Estado antes do turno: usado para desfazê-lo se falhar no meio
        before = agent.get_state(config)
        # Conversa sem checkpoint (ex.: gravada antes do checkpointer em SQLite): reconstrói
        # o contexto a partir do histórico salvo
        history = (
            []
            if before.values
            else to_agent_messages(load_conversation(context.user_id, conversation_id))
        )
        graph_input = {"messages": [*history, HumanMessage(question)]}
        yield from _stream(agent, graph_input, config, context, tools)
        yield _finish(agent, config, context, question, tools)
    except GeneratorExit:
        # O cliente desconectou no meio do turno: desfaz para não deixar o checkpoint pela metade
        logger.warning("Cliente desconectou no meio do turno (thread %s)", conversation_id)
        _rollback(agent, config, before)
        raise
    except Exception:  # noqa: BLE001 - qualquer falha vira mensagem amigável ao usuário
        # Detalhes técnicos só no log (e no trace do LangSmith), não para o cliente
        logger.exception("Falha ao executar o agente (thread %s)", conversation_id)
        _rollback(agent, config, before)
        yield ErrorEvent(ERROR_ANSWER)
    finally:
        turn_gate.release(conversation_id)
    yield DoneEvent()


_DECISION_TEXT = {"approve": "Aprovar", "edit": "Editar e aprovar", "reject": "Rejeitar"}


def _close_after_decision(agent: Agent, config: RunnableConfig, user_id: str) -> str | None:
    """Se a decisão foi gravada mas a resposta falhou, encerra o turno com o que foi gravado.

    Desfazer aqui seria errado: o reembolso já está registrado e não pode sumir da conversa.
    """
    state = agent.get_state(config)
    if state.interrupts:  # a decisão não chegou a ser aplicada: continua pendente
        return None
    record = next(iter(list_reimbursements(user_id)), None)
    if record is None:
        return None
    status = record["status"].replace("_", " ")
    answer = f"Decisão gravada: reembolso de R$ {record['amount_brl']:.2f} {status}."
    agent.update_state(config, {"messages": [AIMessage(answer)]}, as_node="finalizar")
    return answer


def resume_turn(
    agent: Agent,
    context: UserContext,
    conversation_id: str,
    decision: HumanDecision,
    channel: str = "api",
) -> Iterator[ChatEvent]:
    """Retoma a execução pausada com a decisão de uma pessoa. Exige `reserve_turn` antes.

    A alçada vem de `context.role`, definido por quem chama a partir do usuário logado.
    """
    config = _config(context.user_id, conversation_id, channel)
    tools: list[dict[str, Any]] = []
    question = f"[Decisão] {_DECISION_TEXT[decision.action]}"
    if decision.comment:
        question += f": {decision.comment}"
    try:
        yield ConversationEvent(conversation_id)
        command: Command[Any] = Command(resume=decision.model_dump())
        yield from _stream(agent, command, config, context, tools)
        yield _finish(agent, config, context, question, tools)
    except GeneratorExit:
        logger.warning("Cliente desconectou na retomada (thread %s)", conversation_id)
        _close_after_decision(agent, config, context.user_id)
        raise
    except Exception:  # noqa: BLE001
        logger.exception("Falha ao retomar o agente (thread %s)", conversation_id)
        answer = _close_after_decision(agent, config, context.user_id)
        if answer is None:
            yield ErrorEvent(ERROR_ANSWER)
        else:
            save_turn(context.user_id, conversation_id, question, answer, tools)
            yield AnswerEvent(answer, tools)
    finally:
        turn_gate.release(conversation_id)
    yield DoneEvent()
