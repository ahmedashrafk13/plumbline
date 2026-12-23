"""``plumbline.toml`` loading.

Example::

    [eval]
    dataset = "datasets/support_golden.jsonl"
    target = "examples.support_agent.app:target"
    scorers = "examples.support_agent.app:scorers"
    repeats = 1
    concurrency = 8

    [eval.params]           # passed to the target factory
    prompt_version = "v2"

    [gate]
    baseline = "baselines/main.json"
    alpha = 0.05
    mode = "regression"

    [[gate.metrics]]
    name = "correctness"
    direction = "higher"
    margin = 0.02
    floor = 0.80
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore

from .gate import MetricRule


@dataclass
class Config:
    root: Path
    dataset: str
    target: str
    scorers: str | None
    repeats: int = 1
    concurrency: int = 8
    params: dict[str, Any] = field(default_factory=dict)
    baseline: str = "baselines/main.json"
    alpha: float = 0.05
    mode: str = "regression"
    metrics: list[MetricRule] = field(default_factory=list)
    project: str = "default"

    def path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else self.root / q


def load_config(path: str | Path = "plumbline.toml") -> Config:
    path = Path(path).resolve()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    ev, gate = data.get("eval", {}), data.get("gate", {})
    for key in ("dataset", "target"):
        if key not in ev:
            raise ValueError(f"{path}: [eval].{key} is required")
    allowed = set(MetricRule.__dataclass_fields__)
    rules = []
    for m in gate.get("metrics", []):
        unknown = set(m) - allowed
        if unknown:
            raise ValueError(f"{path}: unknown keys in [[gate.metrics]]: {sorted(unknown)}")
        rules.append(MetricRule(**m))
    return Config(root=path.parent, dataset=ev["dataset"], target=ev["target"],
                  scorers=ev.get("scorers"), repeats=int(ev.get("repeats", 1)),
                  concurrency=int(ev.get("concurrency", 8)), params=dict(ev.get("params", {})),
                  baseline=gate.get("baseline", "baselines/main.json"),
                  alpha=float(gate.get("alpha", 0.05)), mode=gate.get("mode", "regression"),
                  metrics=rules, project=data.get("project", "default"))


def import_object(spec: str, root: Path | None = None) -> Any:
    """Import ``package.module:attr``; the config directory is put on sys.path."""
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"expected 'module:attribute', got {spec!r}")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def build_target(cfg: Config, overrides: dict[str, Any] | None = None) -> Callable:
    factory = import_object(cfg.target, cfg.root)
    params = {**cfg.params, **(overrides or {})}
    return factory(**params) if params else factory()


def build_scorers(cfg: Config, overrides: dict[str, Any] | None = None) -> list:
    if not cfg.scorers:
        from ..evals.scorers import default_scorers
        return default_scorers()
    obj = import_object(cfg.scorers, cfg.root)
    return obj(**(overrides or {})) if callable(obj) else list(obj)
