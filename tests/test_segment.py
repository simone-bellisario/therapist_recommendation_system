"""Sentence splitting."""

from matcher.segment import split_sentences


def test_splits_a_multi_sentence_answer():
    text = "I feel anxious at work.  My partner and I argue a lot! Can therapy help me?"
    assert split_sentences(text) == [
        "I feel anxious at work.",
        "My partner and I argue a lot!",
        "Can therapy help me?",
    ]


def test_drops_empty_and_short_fragments():
    assert split_sentences("") == []
    assert split_sentences("  \n ") == []
    assert split_sentences("Hello. I feel sad every single day.") == ["I feel sad every single day."]
