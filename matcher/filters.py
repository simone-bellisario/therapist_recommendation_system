"""Filter therapists by the patient's intake answers, and explain every exclusion.

Filters are never relaxed: when few therapists remain, the result says why.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matcher.config import DEFAULT_CONFIG
from matcher.intake import NO_PREFERENCE, PatientPreferences
from matcher.vocab import check_therapist_approaches, load_approaches

THERAPISTS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "therapists" / "therapists_v1.json"
)

Therapist = Mapping[str, Any]

# Patient option -> `gender` value in the therapist profiles
PROFILE_GENDERS = {"woman": "female", "man": "male", "non_binary": "non_binary"}

GENDER_FILTER = "therapist gender"
PSYCHOTHERAPIST_FILTER = "psychotherapist"
APPROACH_FILTER = "type of therapy"


@dataclass(frozen=True)
class Reason:
    """Why one filter excluded a therapist."""

    filter: str
    detail: str


@dataclass(frozen=True)
class ExcludedTherapist:
    """A therapist who cannot be recommended, with every reason."""

    therapist: Therapist
    reasons: tuple[Reason, ...]


@dataclass(frozen=True)
class FilterResult:
    """Eligible and excluded therapists, in input order.

    `message` is set only when few therapists are eligible.
    """

    eligible: tuple[Therapist, ...]
    excluded: tuple[ExcludedTherapist, ...]
    message: str | None = None


def load_therapists(path: Path = THERAPISTS_PATH) -> list[Therapist]:
    """Read the therapist profiles and check their approaches against the vocabulary."""
    therapists = json.loads(path.read_text(encoding="utf-8"))["therapists"]
    check_therapist_approaches(therapists, load_approaches())
    return therapists


def _readable(value: str) -> str:
    """Turn a stored value such as `non_binary` into words."""
    return value.replace("non_", "non-").replace("_", " ")


def exclusion_reasons(therapist: Therapist, prefs: PatientPreferences) -> tuple[Reason, ...]:
    """Return one reason per filter the therapist fails, or nothing if eligible."""
    reasons = []
    wanted_gender = prefs.therapist_gender
    if wanted_gender != NO_PREFERENCE and therapist["gender"] != PROFILE_GENDERS[wanted_gender]:
        detail = f"gender is {_readable(therapist['gender'])}, you asked for {_readable(wanted_gender)}"
        reasons.append(Reason(GENDER_FILTER, detail))
    if prefs.wants_psychotherapist == "yes" and not therapist["is_psychotherapist"]:
        reasons.append(Reason(PSYCHOTHERAPIST_FILTER, "is not a psychotherapist"))
    wanted = prefs.preferred_approaches
    if wanted and not set(wanted) & set(therapist["approaches"]):
        detail = f"uses {', '.join(therapist['approaches'])}, you asked for {' or '.join(wanted)}"
        reasons.append(Reason(APPROACH_FILTER, detail))
    return tuple(reasons)


def few_results_message(eligible_count: int, excluded: Sequence[ExcludedTherapist]) -> str:
    """Say how many therapists remain and how many each filter excluded, largest first."""
    noun = "therapist matches" if eligible_count == 1 else "therapists match"
    start = f"Only {eligible_count} {noun}" if eligible_count else "No therapist matches"
    counts = Counter(reason.filter for item in excluded for reason in item.reasons)
    if not counts:
        return f"{start} your answers. No filter excluded anyone."
    limits = ", ".join(f"{name} (excluded {count})" for name, count in counts.most_common())
    return f"{start} your answers. Limited by: {limits}."


def filter_therapists(
    therapists: Sequence[Therapist],
    prefs: PatientPreferences,
    min_eligible: int = DEFAULT_CONFIG.min_eligible,
) -> FilterResult:
    """Split therapists into eligible and excluded.

    With fewer than `min_eligible` eligible therapists, the result also carries
    a message naming the filters that limited it.
    """
    checked = [(therapist, exclusion_reasons(therapist, prefs)) for therapist in therapists]
    eligible = tuple(therapist for therapist, reasons in checked if not reasons)
    excluded = tuple(ExcludedTherapist(item, reasons) for item, reasons in checked if reasons)
    few = len(eligible) < min_eligible
    message = few_results_message(len(eligible), excluded) if few else None
    return FilterResult(eligible, excluded, message)
