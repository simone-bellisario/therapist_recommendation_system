"""Area classification, on the real embedding model."""

from dataclasses import replace

import numpy as np
import pytest

from matcher.classify import (
    Area,
    Evidence,
    SentenceResult,
    AreaScore,
    Taxonomy,
    artifact_path,
    classify_answer,
    load_area_vectors,
    load_taxonomy,
    rank_areas,
    top_areas_for_sentence,
)
from matcher.config import MatcherConfig

ANSWER = (
    "I feel down almost every day and nothing interests me. "
    "My partner and I argue about everything. "
    "I would like to feel more confident in myself."
)


@pytest.fixture(scope="module")
def result():
    return classify_answer(ANSWER)


def test_returns_three_areas_sorted_by_score(result):
    scores = [area.score for area in result.top_areas]
    assert len(scores) == 3
    assert scores == sorted(scores, reverse=True)


def test_total_is_the_sum_of_the_evidence(result):
    for area in result.top_areas:
        assert area.evidence
        assert area.score == pytest.approx(sum(item.score for item in area.evidence))


def test_other_is_never_scored():
    assert "X1" not in {area.id for area in load_taxonomy().areas}
    everything = classify_answer(ANSWER, MatcherConfig(k_per_sentence=100, top_n=100))
    assert len(everything.top_areas) == len(load_taxonomy().areas)
    assert "X1" not in {area.id for area in everything.top_areas}


def test_identical_input_gives_identical_output(result):
    assert classify_answer(ANSWER) == result


def test_sleep_answer_ranks_sleep_in_the_top_three():
    answer = "I can't sleep at night and I wake up at 3 thinking about work"
    top_areas = classify_answer(answer).top_areas
    assert len(top_areas) == 3
    assert "A10" in {area.id for area in top_areas}


def test_third_matches_are_used_only_when_areas_are_missing(result):
    assert {len(item.areas) for item in result.sentences} == {2}
    short = classify_answer("I can't sleep at night and I wake up at 3 thinking about work")
    assert [len(item.areas) for item in short.sentences] == [3]


def test_answer_without_sentences_returns_nothing():
    assert classify_answer("Hi.").top_areas == ()


def test_min_score_and_k_limit_the_areas_of_a_sentence():
    areas = [Area(name, name, "", ()) for name in "ABC"]
    scores = np.array([0.2, 0.6, 0.4])
    kept = top_areas_for_sentence(scores, areas, MatcherConfig(k_per_sentence=2))
    assert [area.id for area in kept] == ["B", "C"]
    kept = top_areas_for_sentence(scores, areas, MatcherConfig(k_per_sentence=2, min_score=0.5))
    assert [area.id for area in kept] == ["B"]


def test_rank_areas_sums_across_sentences():
    results = [
        SentenceResult("one", (AreaScore("A", "a", 0.5), AreaScore("B", "b", 0.4))),
        SentenceResult("two", (AreaScore("B", "b", 0.3),)),
    ]
    ranked = rank_areas(results, top_n=3)
    assert [area.id for area in ranked] == ["B", "A"]
    assert ranked[0].evidence == (Evidence("one", 0.4), Evidence("two", 0.3))


def test_cache_is_reused_and_rebuilt_when_an_input_changes(tmp_path):
    calls = []

    def fake_embed(texts, config):
        calls.append(len(texts))
        return np.eye(len(texts), 4, dtype=np.float32)

    taxonomy = Taxonomy("1", (Area("A", "a", "first", ("x", "y")), Area("B", "b", "second", ("z",))))
    config = MatcherConfig(model_name="org/model")

    def rebuilds(taxonomy, config):
        calls.clear()
        load_area_vectors(taxonomy, config, fake_embed, tmp_path)
        return bool(calls)

    assert artifact_path(taxonomy, config, tmp_path).name == "area_vectors_1_org-model.npz"
    assert rebuilds(taxonomy, config)
    assert not rebuilds(taxonomy, config)
    assert rebuilds(replace(taxonomy, version="2"), config)
    assert rebuilds(taxonomy, replace(config, model_name="org/other"))
    assert rebuilds(taxonomy, replace(config, prompt_name="query"))
