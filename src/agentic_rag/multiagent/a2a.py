"""Troca de mensagens entre agentes pelas convenções do protocolo A2A (0.3.0).

Cada agente especializado publica um cartão (AgentCard) e recebe tarefas (Task) com ciclo de
vida próprio: submitted → working → completed | failed | canceled | rejected. Quem delega não
chama o agente direto: envia uma mensagem, recebe a tarefa na hora e acompanha até terminar.

O transporte aqui é em memória; `api/routers/a2a.py` expõe o mesmo barramento em JSON-RPC.
"""

import contextvars
import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "0.3.0"
_MAX_TASKS = 500  # tarefas guardadas para consulta (tasks/get)


class _Wire(BaseModel):
    """Campos em snake_case no Python e camelCase no JSON, como no protocolo."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class AgentSkill(_Wire):
    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)


class AgentCapabilities(_Wire):
    streaming: bool = False
    push_notifications: bool = False


class AgentCard(_Wire):
    """Cartão do agente: o que ele faz e como falar com ele."""

    protocol_version: str = PROTOCOL_VERSION
    name: str
    description: str
    url: str
    version: str
    preferred_transport: str = "JSONRPC"
    capabilities: AgentCapabilities = AgentCapabilities()
    default_input_modes: list[str] = ["text/plain"]
    default_output_modes: list[str] = ["text/plain", "application/json"]
    skills: list[AgentSkill]


class Part(_Wire):
    kind: Literal["text", "data"] = "text"
    text: str | None = None
    data: dict[str, Any] | None = None


class A2AMessage(_Wire):
    kind: Literal["message"] = "message"
    role: Literal["user", "agent"]
    parts: list[Part]
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    context_id: str | None = None

    def text(self) -> str:
        return "\n".join(part.text for part in self.parts if part.text)


class TaskState(StrEnum):
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    REJECTED = "rejected"


TERMINAL = {TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELED, TaskState.REJECTED}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class TaskStatus(_Wire):
    state: TaskState
    message: A2AMessage | None = None
    timestamp: str = Field(default_factory=_now)


class Artifact(_Wire):
    artifact_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    parts: list[Part]


class Task(_Wire):
    kind: Literal["task"] = "task"
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    context_id: str
    status: TaskStatus
    history: list[A2AMessage] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)


class AgentReply(BaseModel):
    """O que o executor de um agente devolve ao barramento."""

    text: str
    data: dict[str, Any] = Field(default_factory=dict)


Executor = Callable[[str], AgentReply]


class A2ABus:
    """Registro de agentes e tarefas. Executa cada tarefa em uma thread própria."""

    def __init__(self, max_workers: int = 8) -> None:
        self._agents: dict[str, tuple[AgentCard, Executor]] = {}
        self._tasks: OrderedDict[str, tuple[Task, str]] = OrderedDict()  # tarefa e dono
        self._done: dict[str, threading.Event] = {}
        self._errors: dict[str, BaseException] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="a2a")

    def register(self, agent_id: str, card: AgentCard, executor: Executor) -> None:
        self._agents[agent_id] = (card, executor)

    def cards(self) -> dict[str, AgentCard]:
        """Descoberta: os cartões de todos os agentes registrados."""
        return {agent_id: card for agent_id, (card, _) in self._agents.items()}

    def send(
        self, agent_id: str, message: A2AMessage, *, owner: str = "", executor: Any = None
    ) -> Task:
        """`message/send` sem bloqueio: devolve a tarefa em `submitted` (ou `rejected`).

        `executor` troca o executor registrado nesta tarefa (injeção de falha em testes).
        """
        registered = self._agents.get(agent_id)
        task = Task(
            context_id=message.context_id or str(uuid.uuid4()),
            status=TaskStatus(state=TaskState.SUBMITTED),
            history=[message],
        )
        done = threading.Event()
        with self._lock:
            self._tasks[task.id] = (task, owner)
            self._done[task.id] = done
            while len(self._tasks) > _MAX_TASKS:
                old, _ = self._tasks.popitem(last=False)
                self._done.pop(old, None)
                self._errors.pop(old, None)
        # Negociação: o agente recusa na hora o que não tem como atender
        if registered is None or not message.text().strip():
            reason = "Agente desconhecido." if registered is None else "Tarefa sem texto."
            self._finish(task, TaskState.REJECTED, reason)
            return task.model_copy(deep=True)
        # O contexto copiado leva o trace do LangSmith e o stream do grafo para a thread
        context = contextvars.copy_context()
        submitted = task.model_copy(deep=True)  # antes do submit: a thread pode terminar primeiro
        self._pool.submit(context.run, self._run, task, executor or registered[1])
        return submitted

    def _run(self, task: Task, executor: Executor) -> None:
        with self._lock:
            if task.status.state in TERMINAL:  # cancelada antes de começar
                return
            task.status = TaskStatus(state=TaskState.WORKING)
        try:
            reply = executor(task.history[0].text())
        except Exception as exc:  # noqa: BLE001 - a falha vira estado da tarefa
            logger.warning("Tarefa A2A %s falhou: %s", task.id, exc)
            self._errors[task.id] = exc
            self._finish(task, TaskState.FAILED, type(exc).__name__)
            return
        parts = [Part(text=reply.text), Part(kind="data", data=reply.data)]
        self._finish(task, TaskState.COMPLETED, artifact=Artifact(name="resultado", parts=parts))

    def _finish(
        self, task: Task, state: TaskState, reason: str = "", artifact: Artifact | None = None
    ) -> None:
        with self._lock:
            if task.status.state in TERMINAL:  # o primeiro estado final vale (ex.: cancelada)
                return
            message = A2AMessage(role="agent", parts=[Part(text=reason)]) if reason else None
            if artifact:
                task.artifacts.append(artifact)
            task.status = TaskStatus(state=state, message=message)
        if done := self._done.get(task.id):
            done.set()

    def get(self, task_id: str, *, owner: str | None = None) -> Task | None:
        """`tasks/get`. Com `owner`, tarefa de outro dono responde como inexistente."""
        with self._lock:
            found = self._tasks.get(task_id)
            if found is None or (owner is not None and found[1] != owner):
                return None
            return found[0].model_copy(deep=True)

    def cancel(self, task_id: str, *, owner: str | None = None) -> Task | None:
        """`tasks/cancel`: marca como cancelada; um resultado que chegue depois é descartado."""
        if self.get(task_id, owner=owner) is None:
            return None
        self._finish(self._tasks[task_id][0], TaskState.CANCELED, "Cancelada por quem delegou.")
        return self.get(task_id)

    def wait(self, task_id: str, timeout: float) -> Task | None:
        """Espera a tarefa terminar; None se o prazo estourar."""
        done = self._done.get(task_id)
        return self.get(task_id) if done is not None and done.wait(timeout) else None

    def error(self, task_id: str) -> BaseException | None:
        """Exceção original de uma tarefa `failed` (só dentro do processo)."""
        return self._errors.get(task_id)
