"""Offline evidence about each therapist: experience and case vectors.

The evidence is cached in data/artifacts/ and rebuilt when the therapist file, the
taxonomy, the model or a setting it depends on changes.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from matcher.classify import (
    ARTIFACTS_DIR,
    EmbedFn,
    classify_answer,
    load_taxonomy,
    taxonomy_fingerprint,
)
from matcher.config import DEFAULT_CONFIG, MatcherConfig
from matcher.embed import embed_texts
from matcher.filters import Therapist, load_therapists

Case = Mapping[str, Any]

# Settings that do not change the cached evidence
MATCH_ONLY_SETTINGS = (
    "beta",
    "case_neighbors",
    "min_eligible",
    "referral_min_weight",
    "referral_max_gap",
    "referral_clear_lead",
)


@dataclass(frozen=True)
class AreaExperience:
    """Finished and successful cases in one area, with the resulting experience score."""

    area_id: str
    finished: int
    successful: int
    score: float


@dataclass(frozen=True)
class SuccessfulCase:
    """A successful case that patients can be compared with."""

    case_id: str
    presenting_concern: str


@dataclass(frozen=True, eq=False)
class TherapistProfile:
    """All evidence for one therapist. `vectors` has one unit row per case in `cases`."""

    therapist_id: str
    experience: dict[str, AreaExperience]
    cases: tuple[SuccessfulCase, ...]
    vectors: np.ndarray


def case_text(case: Case) -> str:
    """Return the part of a case that describes the patient, not the treatment."""
    return f"{case['presenting_concern']} {case['context']}"


def is_finished(case: Case) -> bool:
    """Ongoing cases have no outcome yet, so they are ignored."""
    return case["ending"] != "ongoing"


def is_successful(case: Case) -> bool:
    """A case is successful if it was completed and the patient improved."""
    return case["ending"] == "completed" and case["outcome"] == "improved"


def experience_score(
    finished: int, successful: int, config: MatcherConfig = DEFAULT_CONFIG
) -> float:
    """Smoothed success rate, scaled down below `volume_cap` successful cases."""
    if finished < config.min_cases:
        return 0.0
    rate = (successful + 1) / (finished + 2)
    return rate * min(successful / config.volume_cap, 1.0)


def case_areas(
    case: Case,
    config: MatcherConfig,
    embed: EmbedFn = embed_texts,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> tuple[str, ...]:
    """Return the area ids of a case from the source set in `case_area_source`."""
    if config.case_area_source == "tags":
        return tuple(case["areas"])
    result = classify_answer(case_text(case), config, embed, artifacts_dir)
    return tuple(area.id for area in result.top_areas)


def area_experience(
    cases: Sequence[Case], areas: Sequence[Sequence[str]], config: MatcherConfig
) -> dict[str, AreaExperience]:
    """Count finished and successful cases per area. `areas` holds the area ids of each case."""
    finished: Counter[str] = Counter()
    successful: Counter[str] = Counter()
    for case, area_ids in zip(cases, areas, strict=True):
        if is_finished(case):
            finished.update(set(area_ids))
        if is_successful(case):
            successful.update(set(area_ids))
    return {
        area_id: AreaExperience(
            area_id,
            finished[area_id],
            successful[area_id],
            experience_score(finished[area_id], successful[area_id], config),
        )
        for area_id in sorted(finished)
    }


def build_profile(
    therapist: Therapist,
    config: MatcherConfig,
    embed: EmbedFn = embed_texts,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> TherapistProfile:
    """Compute the evidence for one therapist."""
    cases = therapist["cases"]
    areas = [case_areas(case, config, embed, artifacts_dir) for case in cases]
    successful = [case for case in cases if is_successful(case)]
    texts = [case_text(case) for case in successful]
    vectors = embed(texts, config) if texts else np.empty((0, 0))
    return TherapistProfile(
        therapist_id=therapist["id"],
        experience=area_experience(cases, areas, config),
        cases=tuple(
            SuccessfulCase(case["case_id"], case["presenting_concern"]) for case in successful
        ),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def _fingerprint(therapists: Sequence[Therapist], config: MatcherConfig) -> str:
    """Hash the therapists, the taxonomy, the model and the settings the evidence depends on."""
    settings = asdict(config)
    for unused in MATCH_ONLY_SETTINGS:
        settings.pop(unused)
    inputs = [therapists, taxonomy_fingerprint(load_taxonomy(), config), settings]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def _to_json(profile: TherapistProfile) -> dict[str, Any]:
    """Return everything except the vectors as JSON-compatible data."""
    return {
        "therapist_id": profile.therapist_id,
        "experience": [asdict(item) for item in profile.experience.values()],
        "cases": [asdict(item) for item in profile.cases],
    }


def _from_json(raw: Mapping[str, Any], vectors: np.ndarray) -> TherapistProfile:
    """Rebuild a profile from its cached parts."""
    return TherapistProfile(
        therapist_id=raw["therapist_id"],
        experience={item["area_id"]: AreaExperience(**item) for item in raw["experience"]},
        cases=tuple(SuccessfulCase(**item) for item in raw["cases"]),
        vectors=vectors,
    )


def profiles_path(config: MatcherConfig, artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    """Return the cache file for this model."""
    return artifacts_dir / f"therapist_profiles_{config.model_name.replace('/', '-')}.npz"


def load_profiles(
    therapists: Sequence[Therapist] | None = None,
    config: MatcherConfig = DEFAULT_CONFIG,
    embed: EmbedFn = embed_texts,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, TherapistProfile]:
    """Read the profiles by therapist id from the cache, rebuilding them if out of date."""
    therapists = load_therapists() if therapists is None else therapists
    path = profiles_path(config, artifacts_dir)
    fingerprint = _fingerprint(therapists, config)
    if path.exists():
        with np.load(path) as cached:
            if str(cached["fingerprint"]) == fingerprint:
                raw = json.loads(str(cached["profiles"]))
                return {
                    item["therapist_id"]: _from_json(item, cached[f"vectors_{item['therapist_id']}"])
                    for item in raw
                }
    profiles = [build_profile(item, config, embed, artifacts_dir) for item in therapists]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        fingerprint=fingerprint,
        profiles=json.dumps([_to_json(profile) for profile in profiles]),
        **{f"vectors_{profile.therapist_id}": profile.vectors for profile in profiles},
    )
    return {profile.therapist_id: profile for profile in profiles}
