"""The controlled list of therapy approaches, and the check that profiles follow it."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

APPROACHES_PATH = Path(__file__).resolve().parents[1] / "data" / "vocab" / "approaches_v1.json"


@dataclass(frozen=True)
class Approach:
    """A therapy approach. `name` is the value used in therapist profiles."""

    id: str
    name: str
    description: str


@lru_cache(maxsize=1)
def load_approaches(path: Path = APPROACHES_PATH) -> tuple[Approach, ...]:
    """Read the approaches, in file order."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        Approach(item["id"], item["name"], item["description"]) for item in raw["approaches"]
    )


def check_therapist_approaches(
    therapists: Sequence[Mapping[str, Any]], approaches: Sequence[Approach]
) -> None:
    """Raise a ValueError naming every therapist approach that is not in the vocabulary."""
    known = {approach.name for approach in approaches}
    unknown = [
        f"{therapist['id']}: {name!r}"
        for therapist in therapists
        for name in therapist["approaches"]
        if name not in known
    ]
    if unknown:
        raise ValueError(f"approaches missing from the vocabulary: {'; '.join(unknown)}")
