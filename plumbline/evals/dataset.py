"""Golden datasets: JSONL files of examples, versioned by content hash so every
eval run records exactly which data it was scored on."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class Example:
    id: str
    input: dict[str, Any]
    expected: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "input": self.input, "expected": self.expected,
                "tags": self.tags, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Example":
        if "id" not in d or "input" not in d:
            raise ValueError(f"example needs 'id' and 'input': {d!r}"[:200])
        return cls(id=str(d["id"]), input=d["input"], expected=d.get("expected") or {},
                   tags=list(d.get("tags") or []), metadata=d.get("metadata") or {})


class Dataset:
    def __init__(self, name: str, examples: Iterable[Example]):
        self.name = name
        self.examples = list(examples)
        ids = [e.id for e in self.examples]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate example ids in {name}: {dupes[:5]}")

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)

    @property
    def version(self) -> str:
        """Content hash: order-independent, changes when any example changes."""
        lines = sorted(json.dumps(e.to_dict(), sort_keys=True, ensure_ascii=False)
                       for e in self.examples)
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]

    def filter(self, tag: str) -> "Dataset":
        return Dataset(f"{self.name}[{tag}]", [e for e in self.examples if tag in e.tags])

    def sample(self, n: int, seed: int = 0) -> "Dataset":
        rng = random.Random(seed)
        picked = rng.sample(self.examples, min(n, len(self.examples)))
        return Dataset(f"{self.name}[sample{n}]", picked)

    def tag_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self.examples:
            for t in e.tags:
                counts[t] = counts.get(t, 0) + 1
        return dict(sorted(counts.items()))

    @classmethod
    def load(cls, path: str | Path, name: str | None = None) -> "Dataset":
        path = Path(path)
        examples = []
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    examples.append(Example.from_dict(json.loads(line)))
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
        return cls(name or path.stem, examples)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for e in self.examples:
                f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")
