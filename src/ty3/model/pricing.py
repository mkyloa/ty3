"""Ціни моделей за 1 млн токенів — щоб `run.log` і звіт показували вартість.

claude-cli рахує вартість сам (`total_cost_usd`), а API-бекенди повертають лише
токени. Ціни змінюються: це довідник, не рахунок. Перевіряй перед бюджетуванням:
  Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
  Gemini:    https://ai.google.dev/gemini-api/docs/pricing
"""

from __future__ import annotations

from dataclasses import dataclass

from .backends.base import Usage

__all__ = ["Price", "PRICES", "price_for", "cost_of"]


@dataclass(frozen=True)
class Price:
    input: float  # $ за 1M некешованих вхідних токенів
    output: float  # $ за 1M вихідних (у т.ч. thinking)
    cache_read: float
    # Запис у кеш Anthropic: 1.25× входу для TTL 5 хв, 2× — для 1 год
    cache_write_5m: float | None = None
    cache_write_1h: float | None = None


def _claude(inp: float, out: float, read: float) -> Price:
    return Price(inp, out, read, cache_write_5m=inp * 1.25, cache_write_1h=inp * 2)


# Ключ — префікс імені моделі; береться найдовший збіг.
PRICES: dict[str, Price] = {
    "claude-opus-5-5": _claude(4.00, 20.00, 0.20),
    "claude-opus-5": _claude(5.00, 25.00, 0.50),
    "claude-sonnet-5-5": _claude(2.00, 10.00, 0.10),
    "claude-sonnet-5": _claude(2.00, 10.00, 0.20),
    "claude-haiku-5-5": _claude(0.10, 0.50, 0.01),
    # Gemini: тариф для промптів ≤200k токенів (усі виклики ty3 менші).
    "gemini-2.5-pro": Price(1.25, 10.00, 0.125),
    "gemini-2.5-flash": Price(0.30, 2.50, 0.03),
    "gemini-3": Price(2.00, 12.00, 0.20),
}


def price_for(model: str) -> Price | None:
    matches = [key for key in PRICES if model.startswith(key)]
    return PRICES[max(matches, key=len)] if matches else None


def cost_of(model: str, usage: Usage, *, cache_ttl: str = "1h") -> float | None:
    """Вартість одного виклику. None — модель невідома, краще ніж вигадана ціна.

    `usage.input_tokens` тут — лише некешована частина (так рахує Anthropic;
    Gemini-адаптер віднімає кешовані сам).
    """
    price = price_for(model)
    if price is None:
        return None
    write = price.cache_write_1h if cache_ttl == "1h" else price.cache_write_5m
    total = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * (write if write is not None else price.input)
    )
    return round(total / 1_000_000, 6)
