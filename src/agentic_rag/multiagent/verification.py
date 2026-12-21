"""Verificação cruzada da resposta e consenso ponderado entre os verificadores.

Três votos independentes sobre o mesmo rascunho, lidos do blackboard:

| Verificador          | Tipo           | Peso | Pergunta                                      |
|----------------------|----------------|------|-----------------------------------------------|
| verificador_fatos    | LLM            | 0,45 | cada afirmação tem apoio na evidência bruta?  |
| auditor_fidelidade   | LLM            | 0,35 | a resposta cumpre as instruções originais?    |
| conferente_valores   | determinístico | 0,20 | cada valor em R$ existe na evidência?         |

Os LLMs classificam o problema (nenhum, menor ou grave) e só o grave vira voto contrário.
Critério: pontuação = Σ(peso × confiança dos que aprovam) / Σ(peso × confiança dos que votam);
abstenção sai da conta. Com o limiar de 0,70, um LLM sozinho contra os outros dois consegue
barrar a resposta, e o conferente sozinho não: ele é exato, mas acusa valores legítimos que a
resposta derivou (ex.: uma soma), então precisa da companhia de um LLM.
"""

import logging
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

from agentic_rag.config import get_settings
from agentic_rag.guardrails.untrusted import wrap_untrusted
from agentic_rag.llm import get_chat_model
from agentic_rag.multiagent.numbers import amounts_in, brl_amounts_in
from agentic_rag.multiagent.prompts import AUDITOR_PROMPT, FACT_CHECKER_PROMPT
from agentic_rag.multiagent.state import Consensus, VegaState, Vote, render_blackboard

logger = logging.getLogger(__name__)

WEIGHTS = {"verificador_fatos": 0.45, "auditor_fidelidade": 0.35, "conferente_valores": 0.20}


class Verdict(BaseModel):
    """Veredito de um verificador."""

    severity: Literal["nenhuma", "menor", "grave"] = Field(
        description="Gravidade do pior problema encontrado. Só 'grave' reprova a resposta."
    )
    confidence: float = Field(ge=0, le=1, description="Certeza do voto, de 0 a 1.")
    reason: str = Field(description="Motivo em uma frase; se houver problema, o que corrigir.")


def _vote(voter: str, approve: bool | None, confidence: float, reason: str) -> dict[str, Any]:
    vote = Vote(
        voter=voter, approve=approve, confidence=confidence, weight=WEIGHTS[voter], reason=reason
    )
    return {"votes": [vote]}


def last_question(state: VegaState) -> str:
    return next((m.text for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


def draft_of(state: VegaState) -> str:
    last = state["messages"][-1]
    return last.text if isinstance(last, AIMessage) else ""


def _case(state: VegaState) -> str:
    """O caso a julgar. O contexto anterior entra para perguntas de acompanhamento."""
    earlier = [
        f"{'Colaborador' if isinstance(m, HumanMessage) else 'Vega'}: {m.text}"
        for m in state["messages"][:-1]
        if isinstance(m, HumanMessage | AIMessage) and m.text
    ][-4:]
    board = render_blackboard(state["blackboard"], evidence=True)
    again = ""
    if feedback := state.get("feedback"):
        # Sem isto cada rodada inventa exigências novas, e uma resposta já corrigida é escalada
        again = (
            "\n\nEsta é uma nova versão. Problemas da anterior (abaixo): confira se foram "
            "resolvidos. Um problema novo só é grave se a resposta estiver errada.\n"
            f"{wrap_untrusted(feedback, 'rodada_anterior')}"
        )
    return (
        f"Conversa recente:\n{wrap_untrusted(chr(10).join(earlier), 'conversa')}\n\n"
        f"Pedido atual: {last_question(state)}\n\n"
        f"Quadro de evidências:\n{wrap_untrusted(board, 'quadro')}\n\n"
        f"Resposta a verificar:\n{wrap_untrusted(draft_of(state), 'rascunho')}{again}"
    )


def _judge(voter: str, prompt: str, state: VegaState) -> dict[str, Any]:
    try:
        model = get_chat_model().with_structured_output(Verdict)
        verdict = model.invoke([SystemMessage(prompt), HumanMessage(_case(state))])
        assert isinstance(verdict, Verdict)
    except Exception:  # noqa: BLE001 - um verificador fora do ar não derruba a resposta
        logger.exception("Verificador %s falhou", voter)
        return _vote(voter, None, 0.0, "Verificador indisponível.")
    return _vote(voter, verdict.severity != "grave", verdict.confidence, verdict.reason)


def verificador_fatos(state: VegaState) -> dict[str, Any]:
    return _judge("verificador_fatos", FACT_CHECKER_PROMPT, state)


def auditor_fidelidade(state: VegaState) -> dict[str, Any]:
    return _judge("auditor_fidelidade", AUDITOR_PROMPT, state)


def conferente_valores(state: VegaState) -> dict[str, Any]:
    """Confere cada valor em reais da resposta contra a evidência e o que o colaborador disse."""
    voter = "conferente_valores"
    amounts = brl_amounts_in(draft_of(state))
    if not amounts:
        return _vote(voter, None, 0.0, "Sem valores em reais para conferir.")
    known = amounts_in(render_blackboard(state["blackboard"], evidence=True))
    for message in state["messages"]:
        if isinstance(message, HumanMessage):
            known |= amounts_in(message.text)
    unknown = sorted(amounts - known)
    if unknown:
        listed = ", ".join(f"R$ {v:.2f}" for v in unknown)
        return _vote(voter, False, 1.0, f"Sem origem na evidência: {listed}.")
    return _vote(voter, True, 1.0, f"{len(amounts)} valor(es) conferido(s).")


def weigh(votes: list[Vote]) -> float | None:
    """Pontuação do consenso, de 0 a 1 (None se todos se abstiveram)."""
    cast_votes = [v for v in votes if v["approve"] is not None and v["confidence"] > 0]
    total = sum(v["weight"] * v["confidence"] for v in cast_votes)
    if not total:
        return None
    return sum(v["weight"] * v["confidence"] for v in cast_votes if v["approve"]) / total


def consenso(state: VegaState) -> dict[str, Any]:
    """Resolve a divergência: aprova, manda revisar ou escala para uma pessoa."""
    settings = get_settings()
    votes = state["votes"]
    score = weigh(votes)
    # Sem nenhum voto válido não há garantia nenhuma: trata como reprovado
    passed = score is not None and score >= settings.consensus_threshold
    revisions = state.get("revisions", 0)
    if passed:
        decision = "aprovar"
    elif revisions < settings.max_revisions:
        decision = "revisar"
    else:
        decision = "escalar"
    result = Consensus(decision=decision, score=round(score or 0.0, 3), votes=votes)  # type: ignore[typeddict-item]
    get_stream_writer()(
        {
            "event": "verification",
            "decision": decision,
            "score": result["score"],
            "votes": [
                {k: v[k] for k in ("voter", "approve", "weight", "reason")}  # type: ignore[literal-required]
                for v in votes
                if v["approve"] is not None
            ],
        }
    )
    logger.info("Consenso: %s (%.2f)", decision, result["score"])
    update: dict[str, Any] = {"consensus": result, "votes": None}
    if decision == "revisar":
        problems = "\n".join(f"- {v['voter']}: {v['reason']}" for v in votes if not v["approve"])
        update["feedback"] = f"Rascunho reprovado:\n{draft_of(state)}\n\nProblemas:\n{problems}"
        update["revisions"] = revisions + 1
    return update
