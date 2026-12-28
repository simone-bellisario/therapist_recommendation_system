"""Intake answers, the approaches vocabulary and the therapist filters."""

import pytest

from matcher.filters import (
    APPROACH_FILTER,
    GENDER_FILTER,
    PSYCHOTHERAPIST_FILTER,
    filter_therapists,
    load_therapists,
)
from matcher.intake import (
    APPROACH_QUESTION,
    NO_PREFERENCE,
    QUESTIONS,
    PatientPreferences,
    approaches_from_answer,
)
from matcher.vocab import check_therapist_approaches, load_approaches


@pytest.fixture(scope="module")
def therapists():
    return load_therapists()


def prefs(gender=NO_PREFERENCE, psychotherapist="not_sure", approaches=()):
    return PatientPreferences(gender, psychotherapist, list(approaches))


def ids(therapists):
    return [therapist["id"] for therapist in therapists]


def reasons(result):
    """Map each excluded therapist to the filters that excluded them."""
    return {item.therapist["id"]: [r.filter for r in item.reasons] for item in result.excluded}


def test_no_preference_returns_everyone(therapists):
    result = filter_therapists(therapists, prefs())
    assert len(result.eligible) == 10
    assert result.excluded == ()
    assert result.message is None


def test_psychotherapist_yes_excludes_only_t004(therapists):
    result = filter_therapists(therapists, prefs(psychotherapist="yes"))
    assert len(result.eligible) == 9
    assert reasons(result) == {"T004": [PSYCHOTHERAPIST_FILTER]}


@pytest.mark.parametrize("answer", ["no", "not_sure"])
def test_other_psychotherapist_answers_keep_everyone(therapists, answer):
    assert len(filter_therapists(therapists, prefs(psychotherapist=answer)).eligible) == 10


@pytest.mark.parametrize(
    ("gender", "expected"),
    [
        ("woman", ["T001", "T003", "T005", "T007", "T009"]),
        ("man", ["T002", "T004", "T006", "T010"]),
        ("non_binary", ["T008"]),
    ],
)
def test_gender_keeps_only_matching_therapists(therapists, gender, expected):
    assert ids(filter_therapists(therapists, prefs(gender)).eligible) == expected


def test_gender_not_stated_is_excluded_when_a_gender_is_chosen(therapists):
    unstated = [{**therapists[0], "gender": "not_stated"}]
    assert filter_therapists(unstated, prefs("woman")).eligible == ()
    assert len(filter_therapists(unstated, prefs()).eligible) == 1


def test_cbt_returns_only_therapists_who_list_it(therapists):
    result = filter_therapists(therapists, prefs(approaches=["CBT"]))
    assert ids(result.eligible) == ["T001", "T005", "T006", "T007"]
    assert all("CBT" in therapist["approaches"] for therapist in result.eligible)


def test_one_of_several_approaches_is_enough(therapists):
    result = filter_therapists(therapists, prefs(approaches=["ACT", "Gestalt"]))
    assert ids(result.eligible) == ["T001", "T008"]


def test_every_therapist_is_eligible_or_excluded_with_all_reasons(therapists):
    result = filter_therapists(therapists, prefs("woman", "yes", ["CBT"]))
    assert ids(result.eligible) == ["T001", "T005", "T007"]
    assert result.message is None
    assert reasons(result) == {
        "T002": [GENDER_FILTER, APPROACH_FILTER],
        "T003": [APPROACH_FILTER],
        "T004": [GENDER_FILTER, PSYCHOTHERAPIST_FILTER, APPROACH_FILTER],
        "T006": [GENDER_FILTER],
        "T008": [GENDER_FILTER, APPROACH_FILTER],
        "T009": [APPROACH_FILTER],
        "T010": [GENDER_FILTER, APPROACH_FILTER],
    }


@pytest.mark.parametrize(
    ("answers", "count", "message"),
    [
        (
            prefs("man", "yes", ["CBT"]),
            1,
            "Only 1 therapist matches your answers. Limited by: therapist gender (excluded 6), "
            "type of therapy (excluded 6), psychotherapist (excluded 1).",
        ),
        (
            prefs("man", approaches=["EMDR"]),
            0,
            "No therapist matches your answers. Limited by: type of therapy (excluded 9), "
            "therapist gender (excluded 6).",
        ),
        (
            prefs(approaches=["ACT", "EMDR"]),
            2,
            "Only 2 therapists match your answers. Limited by: type of therapy (excluded 8).",
        ),
    ],
)
def test_few_results_name_the_limiting_filters(therapists, answers, count, message):
    result = filter_therapists(therapists, answers)
    assert len(result.eligible) == count
    assert result.message == message


@pytest.mark.parametrize(
    ("answers", "error"),
    [
        (("female", "yes", []), "unknown therapist_gender 'female'"),
        (("woman", "maybe", []), "unknown wants_psychotherapist 'maybe'"),
        (("woman", "yes", ["CBT", "Hypnosis"]), "unknown preferred_approaches 'Hypnosis'"),
        (("woman", "yes", [NO_PREFERENCE]), "unknown preferred_approaches 'no_preference'"),
        (("woman", "yes", "CBT"), "must be a list"),
    ],
)
def test_unknown_values_are_rejected(answers, error):
    with pytest.raises(ValueError, match=error):
        PatientPreferences(*answers)


def test_approach_answer_becomes_preferred_approaches():
    assert approaches_from_answer([]) == []
    assert approaches_from_answer([NO_PREFERENCE]) == []
    assert approaches_from_answer(["CBT", "ACT"]) == ["CBT", "ACT"]
    with pytest.raises(ValueError, match="cannot be combined"):
        approaches_from_answer([NO_PREFERENCE, "CBT"])


def test_questions_offer_the_vocabulary():
    assert len(QUESTIONS) == 3
    names = [approach.name for approach in load_approaches()]
    assert list(APPROACH_QUESTION.values) == [NO_PREFERENCE, *names]


def test_vocabulary_entries_are_unique_and_described():
    approaches = load_approaches()
    assert len(approaches) == 11
    assert len({item.id for item in approaches}) == len({item.name for item in approaches}) == 11
    assert all(item.description for item in approaches)


def test_unknown_therapist_approach_is_reported():
    therapist = {"id": "T999", "approaches": ["CBT", "Hypnosis"]}
    with pytest.raises(ValueError, match="T999: 'Hypnosis'"):
        check_therapist_approaches([therapist], load_approaches())
