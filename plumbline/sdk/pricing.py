"""Per-token prices, USD per 1M tokens (input, output).

Anthropic first-party rates as cached on 2026-11-03. Prices change: override
with ``register_price`` or the PLUMBLINE_PRICES env var (JSON:
``{"model": [input, output]}``) to match your contract. Unknown models cost
``None`` rather than a made-up number.
"""
from __future__ import annotations

import json
import os
import re

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    # OpenAI list price (Azure global standard matches); check your contract
    "gpt-4.1-mini": (0.40, 1.60),
    # The offline simulator is priced like a mid-tier model so cost dashboards
    # and cost gates behave realistically in the demo.
    "mock-large": (2.00, 10.00),
    "mock-small": (0.10, 0.50),
}

_env = os.environ.get("PLUMBLINE_PRICES")
if _env:
    for _m, (_i, _o) in json.loads(_env).items():
        PRICES_PER_MTOK[_m] = (float(_i), float(_o))


def register_price(model: str, input_per_mtok: float, output_per_mtok: float) -> None:
    PRICES_PER_MTOK[model] = (float(input_per_mtok), float(output_per_mtok))


_SNAPSHOT = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def estimate_cost(model: str | None, prompt_tokens: int, completion_tokens: int) -> float | None:
    if not model:
        return None
    # providers often answer with a dated snapshot, e.g. gpt-4.1-mini-2025-04-14
    key = model if model in PRICES_PER_MTOK else _SNAPSHOT.sub("", model)
    if key not in PRICES_PER_MTOK:
        return None
    pin, pout = PRICES_PER_MTOK[key]
    return round((prompt_tokens * pin + completion_tokens * pout) / 1_000_000, 8)
