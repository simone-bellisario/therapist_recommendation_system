"""All tunable parameters of the pipeline, in one place."""

from dataclasses import dataclass

CASE_AREA_SOURCES = ("tags", "classifier")


@dataclass(frozen=True)
class MatcherConfig:
    """Settings for embedding, area classification, therapist filtering and matching.

    Attributes:
        model_name: Hugging Face id of a sentence-transformers model.
        prompt_name: Prompt applied to every text, or None for no prompt.
            See matcher/embed.py for the names each model supports.
        alpha: Weight of the concept vector; the example vector gets 1 - alpha.
        k_per_sentence: How many areas each sentence can support. Raised to top_n
            for an answer whose sentences support fewer than top_n areas in total.
        min_score: Lowest sentence score that counts, or None for no limit.
        top_n: How many areas to return for a patient.
        min_eligible: With fewer eligible therapists than this, the filter result
            says which filters limited it.
        case_area_source: Where the areas of a past case come from: "tags" (hand
            tags) or "classifier" (the classifier's top areas for the case text).
        volume_cap: Successful cases in an area needed for full experience credit.
        min_cases: With fewer finished cases in an area than this, experience is 0.
        referral_min_weight: Lowest patient weight (share of the top areas' scores)
            at which an area excludes the therapists who refer it on. Kept low
            because a missed referral is worse than a needless exclusion.
        referral_max_gap: How far below a sentence's best area an area may score in
            that sentence and still exclude. Stops "I drink every evening" from
            excluding on eating, a distant second match.
        referral_clear_lead: How far a sentence's best area must lead its second to
            exclude on its own, even outside the top areas. Catches a problem
            mentioned once in a longer answer about other things.
        case_neighbors: How many of a therapist's most similar cases are averaged.
        beta: Weight of the area match; case similarity gets 1 - beta.
    """

    model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    prompt_name: str | None = None
    alpha: float = 0.5
    k_per_sentence: int = 2
    min_score: float | None = None
    top_n: int = 3
    min_eligible: int = 3
    case_area_source: str = "tags"
    volume_cap: int = 5
    min_cases: int = 3
    referral_min_weight: float = 0.2
    referral_max_gap: float = 0.05
    referral_clear_lead: float = 0.05
    case_neighbors: int = 3
    beta: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if self.k_per_sentence < 1 or self.top_n < 1:
            raise ValueError("k_per_sentence and top_n must be at least 1")
        if self.case_area_source not in CASE_AREA_SOURCES:
            raise ValueError(f"case_area_source must be one of: {', '.join(CASE_AREA_SOURCES)}")
        if self.volume_cap < 1 or self.case_neighbors < 1:
            raise ValueError("volume_cap and case_neighbors must be at least 1")
        if self.min_cases < 0:
            raise ValueError("min_cases cannot be negative")
        if not 0.0 <= self.referral_min_weight <= 1.0:
            raise ValueError("referral_min_weight must be between 0 and 1")
        if self.referral_max_gap < 0:
            raise ValueError("referral_max_gap cannot be negative")
        if self.referral_clear_lead < 0:
            raise ValueError("referral_clear_lead cannot be negative")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must be between 0 and 1")


DEFAULT_CONFIG = MatcherConfig()
