"""Therapist profiles, matching and explanations."""

import json
from dataclasses import replace

import numpy as np
import pytest

from matcher.classify import AreaScore, Classification, SentenceResult, load_taxonomy
from matcher.config import DEFAULT_CONFIG, MatcherConfig
from matcher.explain import explain_match, load_wording, plain_case_text
from matcher.filters import GENDER_FILTER, load_therapists
from matcher.intake import NO_PREFERENCE, PatientPreferences
from matcher.match import REFERRAL_FILTER, area_weights, match, strong_areas
from matcher.therapist_profile import (
    area_experience,
    experience_score,
    is_successful,
    load_profiles,
    profiles_path,
)

STRESS_AND_SLEEP = (
    "I can't sleep because of work stress. "
    "My boss keeps piling on tasks and I lie awake at night worrying about deadlines."
)
GRIEF = (
    "My mother died six months ago and I can't stop crying. "
    "I miss her every day and I feel so alone without her."
)
DRINKING = "I drink every evening and I can't stop. I want to quit drinking."
NO_PREFS = PatientPreferences(NO_PREFERENCE, "not_sure")

# Words that belong in a clinical file, not in a text for patients
DIAGNOSTIC_TERMS = (
    "disorder", "symptom", "diagnosis of", "depressi", "anxiety disorder", "phobia", "panic",
    "trauma", "flashback", "compulsi", "obsessi", "addiction", "dependence", "somatic", "insomnia",
    "contamination",
)


def ids(result):
    return [item.therapist_id for item in result.matches]


@pytest.fixture(scope="module")
def stress_result():
    return match(STRESS_AND_SLEEP, NO_PREFS)


@pytest.fixture(scope="module")
def drinking_result():
    return match(DRINKING, PatientPreferences("woman", "not_sure"), top_k=10)


def test_one_success_scores_lower_than_four_out_of_five():
    assert experience_score(1, 1) < experience_score(5, 4)
    # Also without the minimum number of cases, so the volume cap alone is enough
    assert experience_score(1, 1, MatcherConfig(min_cases=0)) < experience_score(5, 4)


def test_experience_follows_the_formula():
    assert experience_score(5, 4) == pytest.approx(5 / 7 * 4 / 5)
    assert experience_score(9, 8) == pytest.approx(9 / 11)  # capped at 5 successes
    assert experience_score(4, 0) == 0


@pytest.mark.parametrize("finished", [0, 1, 2])
def test_fewer_than_three_cases_give_no_experience(finished):
    assert experience_score(finished, finished) == 0
    assert experience_score(3, 3) > 0


def test_ongoing_cases_are_ignored_and_dropouts_are_not():
    cases = [
        {"ending": "completed", "outcome": "improved"},
        {"ending": "completed", "outcome": "no_change"},
        {"ending": "dropout", "outcome": "no_change"},
        {"ending": "ongoing", "outcome": "improved"},
    ]
    found = area_experience(cases, [["A01"]] * 4, DEFAULT_CONFIG)["A01"]
    assert (found.successful, found.finished) == (1, 3)


def test_weights_sum_to_one(stress_result):
    assert sum(stress_result.weights.values()) == pytest.approx(1)
    assert area_weights([]) == {}


def test_work_stress_and_sleep_ranks_giulia_rinaldi(stress_result):
    assert "T001" in ids(stress_result)


def test_grief_ranks_elena_ferri():
    assert "T003" in ids(match(GRIEF, NO_PREFS))


def referral_exclusions(result):
    """Map each therapist excluded for a referral area to the reason shown."""
    return {
        item.therapist["id"]: reason.detail
        for item in result.excluded
        for reason in item.reasons
        if reason.filter == REFERRAL_FILTER
    }


def test_therapists_with_matching_referral_areas_are_excluded(drinking_result):
    excluded = referral_exclusions(drinking_result)
    assert set(excluded) == {"T001", "T003", "T005", "T008", "T009"}
    assert "Drinking, drugs and other hard-to-stop habits" in excluded["T001"]
    everyone = {item.therapist["id"]: item.reasons for item in drinking_result.excluded}
    assert {r.filter for r in everyone["T008"]} == {GENDER_FILTER, REFERRAL_FILTER}
    assert not set(ids(drinking_result)) & set(everyone)
    assert len(ids(drinking_result)) + len(everyone) == 10


def test_a_therapist_is_not_excluded_from_their_main_work():
    # T006 refers on detoxification only and T007 medically unstable low weight only
    drinking = match(DRINKING, NO_PREFS)
    assert "T006" not in referral_exclusions(drinking)
    assert ids(drinking)[0] == "T006"
    eating = match("I binge every evening and then I skip meals for days.", NO_PREFS)
    assert "T007" not in referral_exclusions(eating)
    assert "T001" in referral_exclusions(eating)


def test_untagged_referrals_do_not_exclude():
    # Couples work (T005, T007, T010) and severe depression (T002) are not tagged
    partner = match("My partner and I argue about everything.", NO_PREFS)
    assert partner.classification.top_areas[0].id == "A13"
    assert referral_exclusions(partner) == {}
    low_mood = match("I feel down almost every day and nothing interests me.", NO_PREFS)
    assert low_mood.classification.top_areas[0].id == "A01"
    assert set(referral_exclusions(low_mood)) == {"T004"}


def test_a_weak_area_does_not_exclude():
    # Frightening events (A06) score far below grief here; T004 and T008 refer them on
    answer = "My mother died six months ago in an accident and I miss her every day."
    result = match(answer, NO_PREFS)
    assert "A06" in result.weights
    assert referral_exclusions(result) == {}
    strict = match(answer, NO_PREFS, config=MatcherConfig(referral_min_weight=0, referral_max_gap=1))
    assert set(referral_exclusions(strict)) == {"T004", "T008"}


def test_strong_areas_need_weight_and_closeness_or_a_clear_lead():
    def strong(*scores, weights):
        areas = tuple(AreaScore(name, name, score) for name, score in scores)
        found = Classification((SentenceResult("one", areas),), ())
        return [area.id for area in strong_areas(found, weights, DEFAULT_CONFIG)]

    assert strong(("A", 0.50), ("B", 0.46), weights={"A": 0.5, "B": 0.5}) == ["A", "B"]
    assert strong(("A", 0.50), ("B", 0.46), weights={"A": 0.9, "B": 0.1}) == ["A"]  # too light
    assert strong(("A", 0.60), ("B", 0.46), weights={"A": 0.5, "B": 0.5}) == ["A"]  # too distant
    assert strong(("A", 0.60), ("B", 0.46), weights={}) == ["A"]  # clear lead, not a top area
    assert strong(("A", 0.50), ("B", 0.46), weights={}) == []  # no clear lead


def test_a_problem_mentioned_once_in_a_longer_answer_still_excludes():
    answer = (
        "I just started a new job in a city I don't know. I don't have friends here yet. "
        "I spend weekends alone. I also smoke weed every day to switch off. "
        "I want to feel at home again."
    )
    assert "T001" in referral_exclusions(match(answer, NO_PREFS))


def test_referral_tags_are_taxonomy_areas():
    known = {area.id for area in load_taxonomy().areas}
    for therapist in load_therapists():
        assert set(therapist["practice"]["refer_on_areas"]) <= known


@pytest.mark.parametrize("answer", [STRESS_AND_SLEEP, GRIEF])
def test_beta_switches_between_area_and_case_rankings(answer):
    both = match(answer, NO_PREFS, top_k=10)
    by_area = match(answer, NO_PREFS, top_k=10, config=MatcherConfig(beta=1))
    by_case = match(answer, NO_PREFS, top_k=10, config=MatcherConfig(beta=0))

    def ranking(key):
        return [
            item.therapist_id
            for item in sorted(both.matches, key=lambda item: (-key(item), item.therapist_id))
        ]

    assert ids(by_area) == ranking(lambda item: item.area_match)
    assert ids(by_case) == ranking(lambda item: item.case_similarity)
    assert ids(by_area) != ids(by_case)


def test_score_combines_area_match_and_case_similarity(stress_result):
    for item in stress_result.matches:
        assert item.score == pytest.approx(0.5 * item.area_match + 0.5 * item.case_similarity)
        assert item.area_match == pytest.approx(sum(area.contribution for area in item.areas))


def test_identical_input_gives_identical_output(stress_result):
    again = match(STRESS_AND_SLEEP, NO_PREFS)
    assert again == stress_result
    before = [explain_match(item) for item in stress_result.matches]
    assert [explain_match(item) for item in again.matches] == before


def test_too_short_answer_returns_a_message():
    result = match("Hi.", NO_PREFS)
    assert result.matches == ()
    assert "too short" in result.message


def test_few_therapists_message_counts_referrals():
    result = match(DRINKING, PatientPreferences("woman", "yes", ["CBT"]))
    assert len(result.matches) < 3
    assert "areas referred to colleagues" in result.message


# --- Explanations ---


def test_explanation_names_counts_and_the_closest_case(stress_result):
    text = explain_match(next(m for m in stress_result.matches if m.therapist_id == "T001"))
    assert "(4 of 6 cases improved)" in text
    assert "sleep problems" in text
    assert "Most similar past case: Woman in her thirties, recently promoted to team lead" in text


def test_every_area_has_patient_wording():
    assert set(load_wording().areas) == {area.id for area in load_taxonomy().areas}


def test_patient_texts_hold_no_area_ids_or_diagnostic_terms():
    wording = load_wording()
    texts = list(wording.areas.values()) + [
        plain_case_text(case["presenting_concern"], wording.case_terms)
        for therapist in load_therapists()
        for case in therapist["cases"]
        if is_successful(case)
    ]
    for text in texts:
        assert not [term for term in DIAGNOSTIC_TERMS if term in text.lower()], text
        assert not set(text.replace(".", " ").split()) & set(wording.areas), text


# --- Cache ---


def test_cache_is_reused_and_rebuilt_when_an_input_changes(tmp_path):
    calls = []

    def fake_embed(texts, config):
        calls.append(len(texts))
        return np.eye(len(texts), 32, dtype=np.float32)

    therapists = load_therapists()[:2]

    def load(therapists=therapists, config=DEFAULT_CONFIG):
        calls.clear()
        return load_profiles(therapists, config, fake_embed, tmp_path)

    first = load()
    assert calls
    second = load()
    assert not calls
    for key, profile in first.items():
        assert np.array_equal(profile.vectors, second[key].vectors)
        assert replace(profile, vectors=None).__dict__ == replace(second[key], vectors=None).__dict__

    load(config=MatcherConfig(beta=0.9))  # only used when matching
    assert not calls
    load(config=MatcherConfig(min_cases=1))
    assert calls
    changed = json.loads(json.dumps(therapists))
    changed[0]["cases"][0]["outcome"] = "no_change"
    load(changed)
    assert calls
    other = MatcherConfig(model_name="org/other")
    load(config=other)
    assert calls
    assert profiles_path(other, tmp_path).exists()


def test_classifier_can_replace_the_hand_tags(tmp_path):
    therapists = load_therapists()[:1]
    config = MatcherConfig(case_area_source="classifier")
    tags = load_profiles(therapists, artifacts_dir=tmp_path)["T001"]
    classified = load_profiles(therapists, config, artifacts_dir=tmp_path)["T001"]
    assert tags.experience["A22"].finished == 6
    assert classified.experience != tags.experience


@pytest.mark.parametrize(
    "setting",
    [
        {"beta": 1.1},
        {"volume_cap": 0},
        {"min_cases": -1},
        {"case_neighbors": 0},
        {"referral_min_weight": 1.5},
        {"referral_max_gap": -0.1},
        {"referral_clear_lead": -0.1},
        {"case_area_source": "x"},
    ],
)
def test_invalid_settings_are_rejected(setting):
    with pytest.raises(ValueError):
        MatcherConfig(**setting)
