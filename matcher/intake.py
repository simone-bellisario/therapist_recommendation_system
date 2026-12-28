"""The open question, the three closed intake questions and the patient's validated answers."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from matcher.vocab import load_approaches

NO_PREFERENCE = "no_preference"

OPEN_QUESTION = (
    "In your own words, tell us about your current situation. What brings you here? "
    "What do you hope therapy can help you with?"
)


@dataclass(frozen=True)
class Option:
    """One possible answer: the stored value and the text shown to the patient."""

    value: str
    label: str
    description: str = ""


@dataclass(frozen=True)
class Question:
    """A closed question. `multiple` allows more than one option."""

    text: str
    options: tuple[Option, ...]
    multiple: bool = False

    @property
    def values(self) -> tuple[str, ...]:
        """The accepted answers, in display order."""
        return tuple(option.value for option in self.options)


GENDER_QUESTION = Question(
    text="Do you have a preference for your therapist's gender?",
    options=(
        Option("woman", "Woman"),
        Option("man", "Man"),
        Option("non_binary", "Non-binary"),
        Option(NO_PREFERENCE, "No preference"),
    ),
)

PSYCHOTHERAPIST_QUESTION = Question(
    text="Are you looking for a psychotherapist?",
    options=(Option("yes", "Yes"), Option("no", "No"), Option("not_sure", "Not sure")),
)

APPROACH_QUESTION = Question(
    text="Do you already have a preferred type of therapy?",
    options=(
        Option(NO_PREFERENCE, "No preference"),
        *(Option(item.name, item.name, item.description) for item in load_approaches()),
    ),
    multiple=True,
)

QUESTIONS = (GENDER_QUESTION, PSYCHOTHERAPIST_QUESTION, APPROACH_QUESTION)


def _check_option(field_name: str, value: str, allowed: Sequence[str]) -> None:
    """Raise a ValueError if `value` is not one of the allowed options."""
    if value not in allowed:
        raise ValueError(f"unknown {field_name} {value!r}; choose from: {', '.join(allowed)}")


@dataclass(frozen=True)
class PatientPreferences:
    """The answers to the intake questions.

    Attributes:
        therapist_gender: A value of GENDER_QUESTION.
        wants_psychotherapist: A value of PSYCHOTHERAPIST_QUESTION.
        preferred_approaches: Approach names from the vocabulary. An empty list
            means no preference; see `approaches_from_answer`.
    """

    therapist_gender: str
    wants_psychotherapist: str
    preferred_approaches: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _check_option("therapist_gender", self.therapist_gender, GENDER_QUESTION.values)
        _check_option(
            "wants_psychotherapist", self.wants_psychotherapist, PSYCHOTHERAPIST_QUESTION.values
        )
        if not isinstance(self.preferred_approaches, list):
            raise ValueError("preferred_approaches must be a list of approach names")
        names = [value for value in APPROACH_QUESTION.values if value != NO_PREFERENCE]
        for name in self.preferred_approaches:
            _check_option("preferred_approaches", name, names)


def approaches_from_answer(selected: Sequence[str]) -> list[str]:
    """Turn the options ticked for APPROACH_QUESTION into `preferred_approaches`."""
    if NO_PREFERENCE not in selected:
        return list(selected)
    if set(selected) != {NO_PREFERENCE}:
        raise ValueError(f"{NO_PREFERENCE!r} cannot be combined with a type of therapy")
    return []
