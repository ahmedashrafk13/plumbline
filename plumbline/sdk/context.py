"""Run-scoped context shared by the eval runner and providers."""
from __future__ import annotations

import contextvars

# Repeat index of the current eval example. Deterministic providers (the mock)
# use it as their seed, so repeat k of a run is reproducible and repeats differ.
eval_seed: contextvars.ContextVar[int | None] = contextvars.ContextVar("plumbline_eval_seed",
                                                                        default=None)


def current_seed() -> int | None:
    return eval_seed.get()
