"""Tools de câmbio: cotação real de moedas via AwesomeAPI e conversão de valores para reais"""

import logging
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

import httpx
from langchain_core.tools import tool

from agentic_rag.config import get_settings

logger = logging.getLogger(__name__)

CENTS = Decimal("0.01")


class QuoteUnavailableError(Exception):
    """Cotação não obtida; a mensagem é devolvida ao agente como resultado da tool."""


@dataclass(frozen=True)
class Quote:
    """Cotação de uma moeda em reais."""

    code: str
    rate: Decimal  # BRL por 1 unidade da moeda, com a precisão devolvida pela API
    date: str


def fetch_quote(currency: str) -> Quote:
    """Consulta a cotação atual da moeda em BRL.

    Raises:
        QuoteUnavailableError: Moeda inexistente ou falha na API.
    """
    settings = get_settings()
    code = currency.strip().upper()
    if settings.vega_offline:
        from agentic_rag.offline import offline_quote

        return offline_quote(code)
    url = f"{settings.exchange_api_url}/{code}-BRL"
    try:
        response = httpx.get(url, timeout=settings.exchange_timeout)
        response.raise_for_status()
        quote = response.json()[f"{code}BRL"]
        # "bid" = preço de compra, usado como taxa de conversão. Lido como texto para
        # o Decimal não herdar o erro de arredondamento do float.
        return Quote(code=code, rate=Decimal(str(quote["bid"])), date=str(quote["create_date"]))
    except httpx.HTTPStatusError as exc:
        logger.warning("Cotação indisponível para %s: %s", code, exc)
        raise QuoteUnavailableError(
            f"Moeda '{code}' não encontrada ou cotação indisponível."
        ) from exc
    except (httpx.HTTPError, KeyError, TypeError, ValueError, InvalidOperation) as exc:
        logger.error("Falha ao consultar a API de câmbio: %s", exc)
        raise QuoteUnavailableError(
            "Não foi possível consultar a cotação agora. Tente novamente."
        ) from exc


@tool
def get_exchange_rate(currency: str) -> str:
    """Busca a cotação atual de uma moeda estrangeira em reais (BRL).

    Use só para informar a cotação. Para converter um valor, use convert_currency.

    Args:
        currency: Código ISO da moeda, ex.: "USD", "EUR", "GBP".
    """
    try:
        quote = fetch_quote(currency)
    except QuoteUnavailableError as exc:
        return str(exc)
    return f"1 {quote.code} = {quote.rate} BRL (cotação de {quote.date})"


@tool
def convert_currency(amount: float, currency: str) -> str:
    """Converte um valor em moeda estrangeira para reais (BRL) com a cotação atual.

    Use sempre que precisar do valor em reais de uma despesa feita no exterior.
    A conta já vem pronta e arredondada em centavos: use o resultado, não refaça a conta.

    Args:
        amount: Valor na moeda estrangeira, ex.: 45.9.
        currency: Código ISO da moeda, ex.: "USD", "EUR", "GBP".
    """
    value = Decimal(str(amount))  # str() evita levar o erro binário do float para o Decimal
    if not value.is_finite() or value <= 0:
        return "O valor a converter deve ser maior que zero."
    try:
        quote = fetch_quote(currency)
    except QuoteUnavailableError as exc:
        return str(exc)
    total = (value * quote.rate).quantize(CENTS, rounding=ROUND_HALF_UP)
    return (
        f"{value} {quote.code} × {quote.rate} BRL/{quote.code} = {total} BRL "
        f"(cotação de {quote.date})"
    )


@tool
def calculate_reimbursement(
    amount_brl: float | None = None, unit_limit_brl: float | None = None, units: float = 1
) -> str:
    """Calcula quanto de uma despesa é reembolsável, aplicando o limite da política.

    A conta já vem pronta: use o resultado, não refaça a conta.

    Args:
        amount_brl: Valor total da despesa em reais (converta antes, se for outra moeda). Omita
            quando a empresa paga uma taxa por unidade, como a quilometragem.
        unit_limit_brl: Limite ou taxa da política por unidade (refeição, diária, dia ou km).
            Omita se a categoria não tiver limite.
        units: Quantidade de unidades, ex.: 3 diárias ou 120 km.
    """
    if amount_brl is None:
        if unit_limit_brl is None or unit_limit_brl <= 0 or units <= 0:
            return "Informe o valor da despesa ou uma taxa e uma quantidade maiores que zero."
        rate = Decimal(str(unit_limit_brl))
        value = (rate * Decimal(str(units))).quantize(CENTS, rounding=ROUND_HALF_UP)
        return f"Taxa: {rate:.2f} × {units:g} = {value} BRL; reembolsável: {value} BRL"
    total = Decimal(str(amount_brl))
    if not total.is_finite() or total <= 0 or units <= 0:
        return "O valor da despesa e a quantidade devem ser maiores que zero."
    if unit_limit_brl is None:
        return f"Despesa de {total.quantize(CENTS)} BRL sem limite informado."
    limit = (Decimal(str(unit_limit_brl)) * Decimal(str(units))).quantize(CENTS)
    refund = min(total, limit).quantize(CENTS, rounding=ROUND_HALF_UP)
    excess = (total - refund).quantize(CENTS, rounding=ROUND_HALF_UP)
    return (
        f"Despesa: {total.quantize(CENTS)} BRL; limite: {unit_limit_brl:.2f} × {units:g} = "
        f"{limit} BRL; reembolsável: {refund} BRL; excedente do colaborador: {excess} BRL"
    )
