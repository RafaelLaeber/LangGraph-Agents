"""Modo offline (VEGA_OFFLINE=true): substitutos determinísticos para rodar sem nenhuma chave.

Serve para avaliar o projeto sem credenciais e para os testes. O grafo, as tools, o A2A, o
watchdog, o consenso e a aprovação humana são os de verdade; só o LLM, os embeddings e o câmbio
são simulados. O "modelo" segue regras simples por papel e não entende perguntas livres.
"""

import hashlib
import math
import re
import unicodedata
import uuid
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda

from agentic_rag.guardrails.scope import INTRODUCTION, OFF_TOPIC_REPLY
from agentic_rag.tools.api_tool import Quote, QuoteUnavailableError

_RATES = {"USD": "5.50", "EUR": "6.20", "GBP": "7.10"}
_CURRENCIES = {"dolar": "USD", "usd": "USD", "euro": "EUR", "eur": "EUR", "libra": "GBP"}
_STOP = set(
    re.findall(
        r"\w+", "de da do das dos em no na um uma o a os as e que para por com qual quanto meu"
    )
)


# Radicais das categorias de despesa, para não usar o limite de uma no lugar de outra
_CATEGORIES = {"hospe", "hotel", "diari", "refei", "almoc", "janta", "taxi", "quilo"}


def offline_quote(code: str) -> Quote:
    """Cotação fixa, para a conta ser sempre a mesma."""
    if code not in _RATES:
        raise QuoteUnavailableError(f"Moeda '{code}' não encontrada ou cotação indisponível.")
    return Quote(code=code, rate=Decimal(_RATES[code]), date="cotação simulada (modo offline)")


def _words(text: str) -> list[str]:
    """Radicais aproximados: sem acento, minúsculas, 5 primeiras letras."""
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [w[:5] for w in re.findall(r"[a-z]{2,}", plain) if w not in _STOP]


class OfflineEmbeddings(Embeddings):
    """Bag-of-words com hash: textos com palavras em comum ficam próximos."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 512
        for word in _words(text):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def _money(text: str) -> tuple[float, str] | None:
    """Primeiro gasto citado: (valor, moeda ISO)."""
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    if m := re.search(r"(\d+(?:[.,]\d+)?)\s*(dolar|usd|euro|eur|libra)", plain):
        return float(m[1].replace(",", ".")), _CURRENCIES[m[2]]
    if m := re.search(r"r\$\s*([\d.]+(?:,\d+)?)|(\d+(?:[.,]\d+)?)\s*reais", plain):
        raw = (m[1] or m[2]).replace(".", "").replace(",", ".")
        return float(raw), "BRL"
    return None


def _best_lines(question: str, evidence: str, count: int = 2) -> list[str]:
    """Linhas da evidência que mais têm palavras da pergunta."""
    wanted = set(_words(question))
    lines = [ln.strip(" -|") for ln in evidence.splitlines() if len(ln.strip()) > 15]
    lines = [ln for ln in lines if not ln.startswith(("[Fonte", "<", "#", "Categoria |"))]
    ranked = sorted(lines, key=lambda ln: len(wanted & set(_words(ln))), reverse=True)
    return ranked[:count]


def _limit(question: str, text: str) -> float | None:
    rows = [ln for ln in text.splitlines() if re.search(r"R\$\s*[\d.,]+ (por|/)", ln)]
    if not rows:
        return None
    best = max(rows, key=lambda ln: len(set(_words(question)) & set(_words(ln))))
    match = re.search(r"R\$\s*([\d.]+,\d{2})", best)
    return float(match[1].replace(".", "").replace(",", ".")) if match else None


def _known_limit(question: str, board: str) -> float | None:
    """Limite já apurado, só se a pergunta não trocar de categoria de despesa."""
    asked = _CATEGORIES & set(_words(question))
    rows = [ln for ln in board.splitlines() if not asked or asked & set(_words(ln))]
    return _limit(question, "\n".join(rows))


def _structured(name: str, messages: Sequence[BaseMessage]) -> dict[str, Any]:
    humans = [m.text for m in messages if isinstance(m, HumanMessage)]
    question = humans[-1] if humans else ""
    plain = " ".join(_words(question))
    if name == "RouteDecision":
        if re.search(r"\bregis|\blance|\blanca|\bsolic", plain) and _money(question):
            route = "solicitacao"
        elif _money(question):
            route = "despesas"
        elif re.search(r"^(ola|oi|bom|boa|obrig)|quem voce|\bchamo\b|futeb|poema", plain):
            route = "direto"
        else:
            route = "politicas"
        return {"route": route, "confidence": 0.95, "reason": "Regra do modo offline."}
    if name == "Verdict":
        draft = question.split("Resposta a verificar:")[-1]
        cited = "R$" not in draft or ".md" in draft or ".pdf" in draft or "Reembolso" in draft
        reason = "Resposta com fonte." if cited else "Instrução 2: falta citar o documento."
        return {"severity": "nenhuma" if cited else "grave", "confidence": 0.9, "reason": reason}
    if name == "Plan":
        steps = [f"Buscar nos documentos: {question}"]
        return {"steps": [*steps, f"Calcular: {question}"] if _money(question) else steps}
    if name == "NextStep":
        ask = next(m.text for m in reversed(messages) if m.type == "human" and not m.name)
        done = sum(isinstance(m, HumanMessage) and m.name == "supervisor" for m in messages)
        order = ["pesquisador", *(["analista"] if _money(ask) else [])]
        return {"next": order[done] if done < len(order) else "responder", "instruction": ask}
    raise NotImplementedError(f"modo offline sem regra para {name}")


def _call(name: str, **args: Any) -> AIMessage:
    call = {"name": name, "args": args, "id": f"off_{uuid.uuid4().hex[:8]}", "type": "tool_call"}
    return AIMessage("", tool_calls=[call])


def _analyst(question: str, results: list[ToolMessage], context: str) -> AIMessage:
    money = _money(question)
    if money is None:
        return AIMessage("A tarefa não informa um valor de despesa.")
    amount, currency = money
    names = [m.name for m in results]
    if currency != "BRL" and "convert_currency" not in names:
        return _call("convert_currency", amount=amount, currency=currency)
    if converted := re.search(r"= ([\d.]+) BRL", "\n".join(m.text for m in results)):
        amount = float(converted[1])
    limit = _limit(question, context)
    if limit is not None and "calculate_reimbursement" not in names:
        units = re.search(r"(\d+)\s*(diaria|noite|refei)", question.lower().replace("á", "a"))
        count = int(units[1]) if units else 1
        return _call(
            "calculate_reimbursement", amount_brl=amount, unit_limit_brl=limit, units=count
        )
    lines = [ln for m in results for ln in m.text.splitlines() if "BRL" in ln]
    return AIMessage("\n".join(lines))


def _reply(messages: Sequence[BaseMessage], tools: set[str]) -> AIMessage:
    humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    last = humans[-1] if humans else 0
    question = messages[last].text
    turn = [m for m in messages[last:] if isinstance(m, ToolMessage)]
    system = messages[0].text if messages else ""
    evidence = "\n".join(m.text for m in turn)
    names = [m.name for m in turn]

    if tools == {"search_policies"}:
        if not turn:
            return _call("search_policies", query=question)
        found = _best_lines(question.split("\n\nQuadro")[0], evidence)
        sources = re.findall(r"\[Fonte: ([^\]]+)\]", evidence)
        return AIMessage("\n".join(found) + f"\nFonte: {sources[0] if sources else '-'}")
    if "convert_currency" in tools and "search_policies" not in tools:
        # O quadro traz gastos de turnos anteriores: o valor e o limite vêm da tarefa
        task = question.split("\n\nQuadro")[0]
        return _analyst(task, turn, task if _limit(task, task) else question)

    search = next((t for t in ("pesquisador_politicas", "search_policies") if t in tools), None)
    if search:
        known = _known_limit(question, system) if _money(question) else None
        if search not in names and known is None:
            key = "tarefa" if search == "pesquisador_politicas" else "query"
            return _call(search, **{key: question})
        context = f"{system}\n{evidence}"
        if "analista_despesas" in tools and _money(question) and "analista_despesas" not in names:
            limit = _known_limit(question, context)
            suffix = f"\nLimite da política: R$ {limit:.2f}".replace(".", ",") if limit else ""
            return _call("analista_despesas", tarefa=f"{question}{suffix} por unidade")
        if "convert_currency" in tools and _money(question):
            step = _analyst(question, [m for m in turn if m.name != search], context)
            if step.tool_calls:
                return step
        paid = re.search(r"reembolsável: ([\d.]+) BRL", evidence)
        if "solicitar_reembolso" in tools and "solicitar_reembolso" not in names and paid:
            spent = re.search(r"Despesa: ([\d.]+) BRL", evidence)
            value = float(paid[1])
            return _call(
                "solicitar_reembolso",
                categoria="Despesa de viagem",
                descricao=question[:200],
                valor_despesa_brl=float(spent[1]) if spent else value,
                valor_brl=value,
                limite_brl=value,
            )
        body = [ln for ln in evidence.splitlines() if ln and not ln.startswith("<")]
        # Na 1ª versão omite a fonte de contas, para a verificação ter o que reprovar
        if "analista_despesas" in names and "reprovada na verificação" not in system:
            body = [ln for ln in body if not ln.startswith("Fonte:")]
            return AIMessage("\n".join(re.sub(r"([\d.]+) BRL", r"R$ \1", ln) for ln in body))
        source = re.search(r"orbita_\w+\.\w+|nimbus_faq\.txt", f"{evidence}\n{system}")
        if source and source[0] not in "\n".join(body):
            body.append(f"Fonte: {source[0]}")
        return AIMessage("\n".join(body) or "Não encontrei essa informação nos documentos.")

    plain = " ".join(_words(question))
    if "save_memory" in tools and "chamo" in plain and not turn:
        return _call("save_memory", content=f"O colaborador disse: {question[:120]}")
    if turn:
        return AIMessage("Anotado.")
    if re.search(r"^(ola|oi|bom|boa|obrig)|quem voce", plain):
        return AIMessage(INTRODUCTION)
    if "Resultados já apurados" in system:
        return AIMessage(system.split("Resultados já apurados para este pedido:\n")[-1])
    earlier = [m.text for m in messages if isinstance(m, AIMessage) and m.text]
    return AIMessage(earlier[-1] if earlier else OFF_TOPIC_REPLY)


class OfflineChatModel(BaseChatModel):
    """Modelo de chat por regras, com tool calling e saída estruturada."""

    @property
    def _llm_type(self) -> str:
        return "vega-offline"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        reply = _reply(messages, set(kwargs.get("tool_names", ())))
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, AIMessage]:
        return self.bind(tool_names=[tool.name for tool in tools])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        return RunnableLambda(lambda msgs: schema(**_structured(schema.__name__, msgs)))
