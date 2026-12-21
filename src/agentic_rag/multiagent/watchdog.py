"""Watchdog Timeout com retry adaptativo para chamadas a agentes.

O agente que trava é abandonado quando o prazo estoura, e a nova tentativa se adapta à causa:
- timeout: prazo maior (multiplicado por `agent_timeout_growth`), porque o anterior não bastou;
- falha transitória (rede, limite de uso): mesma duração, com espera exponencial e jitter;
- falha definitiva (chave inválida, pedido malformado): não tenta de novo.
"""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import openai

from agentic_rag.config import get_settings
from agentic_rag.multiagent.a2a import A2ABus, A2AMessage, Part, Task, TaskState

logger = logging.getLogger(__name__)

_PERMANENT = (
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.BadRequestError,
    openai.NotFoundError,
)


@dataclass
class Attempt:
    task_id: str
    outcome: str
    timeout: float
    seconds: float


@dataclass
class WatchdogResult:
    task: Task | None  # None: todas as tentativas falharam
    attempts: list[Attempt] = field(default_factory=list)


def _chaos(agent_id: str, attempt: int, timeout: float) -> Callable[[str], object] | None:
    """Falha injetada por VEGA_CHAOS="<agente>:<timeout|erro>", só na primeira tentativa."""
    target, _, mode = get_settings().vega_chaos.partition(":")
    if target != agent_id or attempt > 1:
        return None

    def broken(_: str) -> object:
        if mode == "timeout":
            time.sleep(timeout + 1)
        raise ConnectionError("falha injetada por VEGA_CHAOS")

    return broken


def delegate(
    bus: A2ABus,
    agent_id: str,
    text: str,
    *,
    context_id: str | None = None,
    owner: str = "",
    on_status: Callable[[str, str], None] = lambda task_id, status: None,
) -> WatchdogResult:
    """Envia a tarefa ao agente e insiste, dentro do limite, até ele concluir."""
    settings = get_settings()
    timeout = settings.agent_timeout
    result = WatchdogResult(task=None)
    for number in range(1, settings.agent_max_attempts + 1):
        started = time.monotonic()
        message = A2AMessage(role="user", parts=[Part(text=text)], context_id=context_id)
        sent = bus.send(agent_id, message, owner=owner, executor=_chaos(agent_id, number, timeout))
        on_status(sent.id, "working")
        task = bus.wait(sent.id, timeout)
        if task is None:
            # A thread não pode ser morta: cancelar faz o resultado atrasado ser descartado
            bus.cancel(sent.id)
            outcome = "timeout"
        else:
            outcome = str(task.status.state)
        result.attempts.append(
            Attempt(sent.id, outcome, timeout, round(time.monotonic() - started, 2))
        )
        if task is not None and task.status.state is TaskState.COMPLETED:
            on_status(sent.id, "completed")
            result.task = task
            return result

        on_status(sent.id, "failed")
        logger.warning("Watchdog: %s, tentativa %d: %s", agent_id, number, outcome)
        if outcome == "rejected" or isinstance(bus.error(sent.id), _PERMANENT):
            break
        if number == settings.agent_max_attempts:
            break
        if outcome == "timeout":
            timeout *= settings.agent_timeout_growth
        else:
            time.sleep(min(0.5 * 2 ** (number - 1), 4) * random.uniform(0.75, 1.25))
    return result
