"""Вартість викликів: таблиця цін і перетворення usage провайдерів."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ty3.model.backends.anthropic_api import usage_from_message
from ty3.model.backends.base import Usage
from ty3.model.pricing import cost_of, price_for


def test_longest_prefix_wins():
    assert price_for("claude-opus-5-5").input == 4.00
    assert price_for("claude-opus-5").input == 5.00
    assert price_for("gemini-3-pro-preview").output == 12.00


def test_unknown_model_has_no_price():
    assert price_for("gpt-5") is None
    assert cost_of("gpt-5", Usage(input_tokens=10)) is None


def test_cost_combines_all_token_kinds():
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    # 4 + 20 + 0.20 + 4×2 (запис у кеш з TTL 1 год)
    assert cost_of("claude-opus-5-5", usage) == pytest.approx(32.20)
    # TTL 5 хв: запис 1.25×
    assert cost_of("claude-opus-5-5", usage, cache_ttl="5m") == pytest.approx(29.20)


def test_anthropic_usage_mapping():
    raw = SimpleNamespace(
        input_tokens=120,
        output_tokens=900,
        cache_read_input_tokens=30_000,
        cache_creation_input_tokens=None,
    )
    assert usage_from_message(raw) == Usage(120, 900, 30_000, 0)


def test_gemini_usage_counts_thinking_and_does_not_double_bill_cache():
    from ty3.model.backends.gemini import usage_from_metadata

    meta = SimpleNamespace(
        prompt_token_count=10_000,  # уже включає кешовані
        cached_content_token_count=8_000,
        candidates_token_count=500,
        thoughts_token_count=1_500,  # оплачується як вихід
    )
    usage = usage_from_metadata(meta)
    assert usage.input_tokens == 2_000
    assert usage.cache_read_tokens == 8_000
    assert usage.output_tokens == 2_000


def test_gemini_usage_tolerates_missing_metadata():
    from ty3.model.backends.gemini import usage_from_metadata

    assert usage_from_metadata(None) == Usage()
