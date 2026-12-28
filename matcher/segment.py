"""Split a patient's answer into sentences."""

from functools import lru_cache

import spacy
from spacy.language import Language

SPACY_MODEL = "en_core_web_sm"
MIN_WORDS = 3


@lru_cache(maxsize=1)
def _load_nlp() -> Language:
    """Load spaCy once, without the components that sentence splitting ignores."""
    return spacy.load(SPACY_MODEL, exclude=["ner", "tagger", "attribute_ruler", "lemmatizer"])


def _word_count(text: str) -> int:
    """Count whitespace-separated words, ignoring pure punctuation."""
    return sum(any(char.isalnum() for char in token) for token in text.split())


def split_sentences(text: str) -> list[str]:
    """Return the stripped sentences of `text` that have at least MIN_WORDS words."""
    sentences = (sent.text.strip() for sent in _load_nlp()(text).sents)
    return [sentence for sentence in sentences if _word_count(sentence) >= MIN_WORDS]
