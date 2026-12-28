"""Score a patient's sentences against the taxonomy areas and rank the areas.

Every score is a weighted mean of two cosine similarities, so each result can be
traced back to the sentences that produced it.
"""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from matcher.config import DEFAULT_CONFIG, MatcherConfig
from matcher.embed import embed_texts
from matcher.segment import split_sentences

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TAXONOMY_PATH = DATA_DIR / "taxonomy" / "areas_v2.json"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
EXCLUDED_AREA_IDS = frozenset({"X1"})  # "No clear match" has no prototypes

EmbedFn = Callable[[Sequence[str], MatcherConfig], np.ndarray]


@dataclass(frozen=True)
class Area:
    """A taxonomy area that can be scored."""

    id: str
    name: str
    definition: str
    prototypes: tuple[str, ...]

    @property
    def concept_text(self) -> str:
        """Text behind the concept vector."""
        return f"{self.name}: {self.definition}"


@dataclass(frozen=True)
class Taxonomy:
    """The scorable areas of one taxonomy version."""

    version: str
    areas: tuple[Area, ...]


@dataclass(frozen=True)
class AreaVectors:
    """Unit vectors with one row per area, in taxonomy order."""

    concept: np.ndarray
    example: np.ndarray


@dataclass(frozen=True)
class AreaScore:
    """How well one sentence matches one area."""

    id: str
    name: str
    score: float


@dataclass(frozen=True)
class SentenceResult:
    """A sentence with the areas it supports, best first."""

    sentence: str
    areas: tuple[AreaScore, ...]


@dataclass(frozen=True)
class Evidence:
    """A sentence that contributed to an area, with its score."""

    sentence: str
    score: float


@dataclass(frozen=True)
class RankedArea:
    """A patient-level area. `score` is the sum of its evidence scores."""

    id: str
    name: str
    score: float
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class Classification:
    """The per-sentence areas and the final ranking for one answer."""

    sentences: tuple[SentenceResult, ...]
    top_areas: tuple[RankedArea, ...]


def load_taxonomy(path: Path = TAXONOMY_PATH) -> Taxonomy:
    """Read the taxonomy, leaving out the areas that are never scored."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    areas = tuple(
        Area(area["id"], area["name"], area["definition"], tuple(area["prototypes"]))
        for area in raw["areas"]
        if area["id"] not in EXCLUDED_AREA_IDS
    )
    return Taxonomy(version=raw["version"], areas=areas)


def _normalise(vector: np.ndarray) -> np.ndarray:
    """Scale a vector to unit length."""
    return vector / np.linalg.norm(vector)


def build_area_vectors(
    taxonomy: Taxonomy, config: MatcherConfig, embed: EmbedFn = embed_texts
) -> AreaVectors:
    """Embed the concept text and the mean prototype of every area."""
    concept = embed([area.concept_text for area in taxonomy.areas], config)
    example = np.stack(
        [_normalise(embed(area.prototypes, config).mean(axis=0)) for area in taxonomy.areas]
    )
    return AreaVectors(concept=concept, example=example)


def artifact_path(
    taxonomy: Taxonomy, config: MatcherConfig, artifacts_dir: Path = ARTIFACTS_DIR
) -> Path:
    """Return the cache file for this taxonomy version and model."""
    model = config.model_name.replace("/", "-")
    return artifacts_dir / f"area_vectors_{taxonomy.version}_{model}.npz"


def taxonomy_fingerprint(taxonomy: Taxonomy, config: MatcherConfig) -> str:
    """Hash everything the area vectors depend on.

    The file name covers the version and model. The hash also catches a changed
    prompt, or taxonomy text edited without a version bump.
    """
    inputs = [
        config.model_name,
        config.prompt_name,
        taxonomy.version,
        [[area.id, area.concept_text, area.prototypes] for area in taxonomy.areas],
    ]
    return hashlib.sha256(json.dumps(inputs).encode("utf-8")).hexdigest()


def load_area_vectors(
    taxonomy: Taxonomy,
    config: MatcherConfig,
    embed: EmbedFn = embed_texts,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> AreaVectors:
    """Read the area vectors from the cache, rebuilding them if they are out of date."""
    path = artifact_path(taxonomy, config, artifacts_dir)
    fingerprint = taxonomy_fingerprint(taxonomy, config)
    if path.exists():
        with np.load(path) as cached:
            if str(cached["fingerprint"]) == fingerprint:
                return AreaVectors(concept=cached["concept"], example=cached["example"])
    vectors = build_area_vectors(taxonomy, config, embed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fingerprint=fingerprint, concept=vectors.concept, example=vectors.example)
    return vectors


def score_sentences(sentences: np.ndarray, areas: AreaVectors, alpha: float) -> np.ndarray:
    """Return a sentence x area score matrix. All vectors have unit length, so dot = cosine."""
    return alpha * (sentences @ areas.concept.T) + (1 - alpha) * (sentences @ areas.example.T)


def top_areas_for_sentence(
    scores: np.ndarray, areas: Sequence[Area], config: MatcherConfig
) -> tuple[AreaScore, ...]:
    """Return the best areas for one sentence. Ties keep the taxonomy order."""
    best = np.argsort(-scores, kind="stable")[: config.k_per_sentence]
    return tuple(
        AreaScore(areas[i].id, areas[i].name, float(scores[i]))
        for i in best
        if config.min_score is None or scores[i] >= config.min_score
    )


def rank_areas(results: Sequence[SentenceResult], top_n: int) -> tuple[RankedArea, ...]:
    """Sum the sentence scores per area and return the `top_n` highest."""
    names: dict[str, str] = {}
    evidence: dict[str, list[Evidence]] = {}
    for result in results:
        for area in result.areas:
            names[area.id] = area.name
            evidence.setdefault(area.id, []).append(Evidence(result.sentence, area.score))
    ranked = [
        RankedArea(area_id, names[area_id], sum(item.score for item in items), tuple(items))
        for area_id, items in evidence.items()
    ]
    return tuple(sorted(ranked, key=lambda area: (-area.score, area.id))[:top_n])


def _classify_scores(
    sentences: Sequence[str], scores: np.ndarray, areas: Sequence[Area], config: MatcherConfig
) -> Classification:
    """Pick the areas of each sentence, then rank them for the whole answer."""
    results = tuple(
        SentenceResult(sentence, top_areas_for_sentence(row, areas, config))
        for sentence, row in zip(sentences, scores)
    )
    return Classification(sentences=results, top_areas=rank_areas(results, config.top_n))


def classify_answer(
    text: str,
    config: MatcherConfig = DEFAULT_CONFIG,
    embed: EmbedFn = embed_texts,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Classification:
    """Classify a patient's answer into its top areas.

    Each sentence supports `k_per_sentence` areas. If that gives fewer than
    `top_n` areas in total, as in a one-sentence answer, each sentence supports
    `top_n` areas instead. Fewer can still come back when `min_score` is set.
    """
    sentences = split_sentences(text)
    if not sentences:
        return Classification(sentences=(), top_areas=())
    taxonomy = load_taxonomy()
    vectors = load_area_vectors(taxonomy, config, embed, artifacts_dir)
    scores = score_sentences(embed(sentences, config), vectors, config.alpha)
    result = _classify_scores(sentences, scores, taxonomy.areas, config)
    if len(result.top_areas) < config.top_n and config.k_per_sentence < config.top_n:
        wider = replace(config, k_per_sentence=config.top_n)
        result = _classify_scores(sentences, scores, taxonomy.areas, wider)
    return result
