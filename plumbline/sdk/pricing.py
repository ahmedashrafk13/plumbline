"""Per-token prices, USD per 1M tokens (input, output).

Anthropic first-party rates as cached on 2026-11-03. Prices change: override
with ``register_price`` or the PLUMBLINE_PRICES env var (JSON:
``{"model": [input, output]}``) to match your contract. Unknown models cost
``None`` rather than a made-up number.
"""
from __future__ import annotations

import json
import os

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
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


def estimate_cost(model: str | None, prompt_tokens: int, completion_tokens: int) -> float | None:
    if not model or model not in PRICES_PER_MTOK:
        return None
    pin, pout = PRICES_PER_MTOK[model]
    return round((prompt_tokens * pin + completion_tokens * pout) / 1_000_000, 8)
