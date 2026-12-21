"""Leitura de valores em texto, nos formatos 1.234,56 e 1234.56."""

import re

_NUMBER = r"\d{1,3}(?:\.\d{3})+(?!\d)(?:,\d+)?|\d+(?:[.,]\d+)?"
_ANY = re.compile(_NUMBER)
_BRL = re.compile(rf"(?:R\$\s*({_NUMBER})|({_NUMBER})\s*(?:BRL|reais)\b)")


def _parse(text: str) -> float:
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", text):  # 1.250 = mil duzentos e cinquenta
        text = text.replace(".", "")
    return round(float(text), 2)


def amounts_in(text: str) -> set[float]:
    """Todos os números do texto, com duas casas."""
    return {_parse(m) for m in _ANY.findall(text)}


def brl_amounts_in(text: str) -> set[float]:
    """Só os valores em reais (R$ 110,00, 110.00 BRL ou 110 reais)."""
    return {_parse(a or b) for a, b in _BRL.findall(text)}
