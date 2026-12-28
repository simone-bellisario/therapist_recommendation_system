"""Explain each recommendation in plain language, without area ids or diagnostic terms."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from matcher.match import AreaContribution, TherapistMatch

WORDING_PATH = Path(__file__).resolve().parents[1] / "data" / "vocab" / "patient_wording_v1.json"


@dataclass(frozen=True)
class Wording:
    """Words shown to patients: one phrase per area id, and replacements for case text."""

    areas: dict[str, str]
    case_terms: dict[str, str]


@lru_cache(maxsize=1)
def load_wording(path: Path = WORDING_PATH) -> Wording:
    """Read the patient wording."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Wording(raw["areas"], raw["case_terms"])


def plain_case_text(text: str, case_terms: dict[str, str]) -> str:
    """Replace the diagnostic terms in a case description, longest term first."""
    for term in sorted(case_terms, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(term)}\b", case_terms[term], text, flags=re.IGNORECASE)
    return text


def _join(phrases: Sequence[str]) -> str:
    """Join phrases as in 'a, b and c'."""
    return " and ".join(filter(None, [", ".join(phrases[:-1]), phrases[-1]]))


def _experience_sentences(areas: Sequence[AreaContribution], names: dict[str, str]) -> list[str]:
    """Describe the areas that count towards the score, then those with only a few cases."""
    counted = [
        f"{names[area.area_id]} ({area.successful} of {area.finished} cases improved)"
        for area in areas
        if area.contribution > 0
    ]
    few = [
        names[area.area_id] for area in areas if area.contribution == 0 and area.successful > 0
    ]
    sentences = []
    if counted:
        sentences.append(f"Experience with {_join(counted)}.")
    if few:
        sentences.append(f"{'Also some' if counted else 'Some'} experience with {_join(few)}.")
    return sentences or ["No past cases on the topics you describe."]


def explain_match(match: TherapistMatch) -> str:
    """Return a short explanation of one match for the patient."""
    wording = load_wording()
    sentences = _experience_sentences(match.areas, wording.areas)
    if match.most_similar_case:
        case = plain_case_text(match.most_similar_case.presenting_concern, wording.case_terms)
        sentences.append(f"Most similar past case: {case.rstrip('.')}.")
    return " ".join(sentences)
