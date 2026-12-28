"""Load the sentence-embedding model once and embed texts.

Prompt names, for `MatcherConfig.prompt_name`:
- sentence-transformers/paraphrase-multilingual-mpnet-base-v2 (default) defines
  no prompts, so `prompt_name` must stay None.
- Other models list theirs in `SentenceTransformer(name).prompts`. An unknown
  name raises a ValueError.
"""

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from matcher.config import DEFAULT_CONFIG, MatcherConfig


@lru_cache(maxsize=1)
def load_model(model_name: str) -> SentenceTransformer:
    """Load `model_name` on the CPU in float32, once per process."""
    return SentenceTransformer(model_name, device="cpu", model_kwargs={"dtype": torch.float32})


def embed_texts(texts: Sequence[str], config: MatcherConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Return one L2-normalised float32 row per text."""
    vectors = load_model(config.model_name).encode(
        list(texts),
        prompt_name=config.prompt_name,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)
