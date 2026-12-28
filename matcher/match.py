"""Match a patient to therapists: filter, score and rank, with the evidence for each score.

S = beta * T + (1 - beta) * C, where T is the experience in the patient's areas
and C the similarity between the patient's answer and the therapist's successful cases.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from matcher.classify import (
    ARTIFACTS_DIR,
    AreaScore,
    Classification,
    EmbedFn,
    RankedArea,
    classify_answer,
)
from matcher.config import DEFAULT_CONFIG, MatcherConfig
from matcher.embed import embed_texts
from matcher.filters import (
    ExcludedTherapist,
    FilterResult,
    Reason,
    Therapist,
    few_results_message,
    filter_therapists,
    load_therapists,
)
from matcher.intake import PatientPreferences
from matcher.therapist_profile import SuccessfulCase, TherapistProfile, load_profiles

REFERRAL_FILTER = "areas referred to colleagues"


@dataclass(frozen=True)
class AreaContribution:
    """What one patient area adds to T, with the case counts behind it.

    `contribution` is 0 when the therapist has too few finished cases in the area.
    """

    area_id: str
    name: str
    weight: float
    experience: float
    contribution: float
    successful: int
    finished: int


@dataclass(frozen=True)
class SimilarCase:
    """A successful case and its cosine similarity to the patient's answer."""

    case_id: str
    presenting_concern: str
    similarity: float


@dataclass(frozen=True)
class TherapistMatch:
    """One scored therapist. `areas` lists the patient's areas in which the therapist
    has finished cases, largest contribution to T first."""

    therapist_id: str
    display_name: str
    score: float
    area_match: float
    case_similarity: float
    areas: tuple[AreaContribution, ...]
    most_similar_case: SimilarCase | None


@dataclass(frozen=True)
class MatchResult:
    """The top matches, the patient's areas behind them and every exclusion.

    `message` is set when few therapists were eligible or the answer was too short.
    """

    matches: tuple[TherapistMatch, ...]
    classification: Classification
    weights: dict[str, float]
    excluded: tuple[ExcludedTherapist, ...]
    message: str | None = None


def area_weights(areas: Sequence[RankedArea]) -> dict[str, float]:
    """Scale the area scores to sum to 1. Negative scores count as 0."""
    scores = {area.id: max(area.score, 0.0) for area in areas}
    total = sum(scores.values())
    return {area_id: score / total for area_id, score in scores.items()} if total else {}


def strong_areas(
    classification: Classification, weights: Mapping[str, float], config: MatcherConfig
) -> tuple[AreaScore, ...]:
    """Return the patient's areas that are clear enough to exclude a therapist.

    A top area counts if it has `referral_min_weight` and scores within
    `referral_max_gap` of the best area in some sentence. Any area counts if it leads
    the second area of a sentence by `referral_clear_lead`, so that a problem
    mentioned once in a longer answer is not lost.
    """
    strong: dict[str, AreaScore] = {}
    for sentence in classification.sentences:
        for rank, area in enumerate(sentence.areas):
            close = sentence.areas[0].score - area.score <= config.referral_max_gap
            heavy = weights.get(area.id, 0.0) >= config.referral_min_weight
            runner_up = sentence.areas[1].score if len(sentence.areas) > 1 else 0.0
            leads = rank == 0 and area.score - runner_up >= config.referral_clear_lead
            if (area.id in weights and close and heavy) or leads:
                strong.setdefault(area.id, area)
    return tuple(strong.values())


def exclude_referrals(
    therapists: Sequence[Therapist],
    filtered: FilterResult,
    strong: Sequence[AreaScore],
    min_eligible: int,
) -> FilterResult:
    """Also exclude therapists who refer on a strong area of the patient, saying which."""
    earlier = {item.therapist["id"]: item.reasons for item in filtered.excluded}
    eligible, excluded = [], []
    for therapist in therapists:
        reasons = earlier.get(therapist["id"], ())
        refers = therapist["practice"]["refer_on_areas"]
        names = [area.name for area in strong if area.id in refers]
        if names:
            reasons += (Reason(REFERRAL_FILTER, f"refers on: {', '.join(names)}"),)
        if reasons:
            excluded.append(ExcludedTherapist(therapist, reasons))
        else:
            eligible.append(therapist)
    few = len(eligible) < min_eligible
    message = few_results_message(len(eligible), excluded) if few else None
    return FilterResult(tuple(eligible), tuple(excluded), message)


def area_contributions(
    areas: Sequence[RankedArea], weights: Mapping[str, float], profile: TherapistProfile
) -> tuple[AreaContribution, ...]:
    """Return w[a] * d[a] for each patient area with finished cases, largest first."""
    found = []
    for area in areas:
        experience = profile.experience.get(area.id)
        if experience is None:
            continue
        found.append(
            AreaContribution(
                area_id=area.id,
                name=area.name,
                weight=weights[area.id],
                experience=experience.score,
                contribution=weights[area.id] * experience.score,
                successful=experience.successful,
                finished=experience.finished,
            )
        )
    return tuple(sorted(found, key=lambda item: -item.contribution))


def similar_cases(answer: np.ndarray, profile: TherapistProfile) -> tuple[SimilarCase, ...]:
    """Rank the therapist's successful cases by similarity. Vectors are unit length."""
    if not profile.cases:
        return ()
    similarities = profile.vectors @ answer
    order = np.argsort(-similarities, kind="stable")

    def similar(index: int) -> SimilarCase:
        case: SuccessfulCase = profile.cases[index]
        return SimilarCase(case.case_id, case.presenting_concern, float(similarities[index]))

    return tuple(similar(index) for index in order)


def score_therapist(
    therapist: Therapist,
    profile: TherapistProfile,
    areas: Sequence[RankedArea],
    weights: Mapping[str, float],
    answer: np.ndarray,
    config: MatcherConfig,
) -> TherapistMatch:
    """Compute T, C and S for one therapist."""
    contributions = area_contributions(areas, weights, profile)
    area_match = sum(item.contribution for item in contributions)
    cases = similar_cases(answer, profile)
    nearest = [case.similarity for case in cases[: config.case_neighbors]]
    case_similarity = sum(nearest) / len(nearest) if nearest else 0.0
    return TherapistMatch(
        therapist_id=therapist["id"],
        display_name=therapist["display_name"],
        score=config.beta * area_match + (1 - config.beta) * case_similarity,
        area_match=area_match,
        case_similarity=case_similarity,
        areas=contributions,
        most_similar_case=cases[0] if cases else None,
    )


def match(
    answer: str,
    prefs: PatientPreferences,
    top_k: int = 3,
    config: MatcherConfig = DEFAULT_CONFIG,
    embed: EmbedFn = embed_texts,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> MatchResult:
    """Return the `top_k` best therapists for a patient. Ties are broken by therapist id."""
    therapists = load_therapists()
    filtered = filter_therapists(therapists, prefs, config.min_eligible)
    classification = classify_answer(answer, config, embed, artifacts_dir)
    weights = area_weights(classification.top_areas)
    if not weights:
        message = "The answer is too short to match. Please write at least one full sentence."
        return MatchResult((), classification, {}, filtered.excluded, message)
    profiles = load_profiles(therapists, config, embed, artifacts_dir)
    strong = strong_areas(classification, weights, config)
    result = exclude_referrals(therapists, filtered, strong, config.min_eligible)
    vector = embed([answer], config)[0]
    scored = [
        score_therapist(
            item, profiles[item["id"]], classification.top_areas, weights, vector, config
        )
        for item in result.eligible
    ]
    ranked = sorted(scored, key=lambda item: (-item.score, item.therapist_id))
    return MatchResult(
        tuple(ranked[:top_k]), classification, weights, result.excluded, result.message
    )
