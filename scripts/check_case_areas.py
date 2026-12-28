"""Compare the hand-tagged areas of every past case with the classifier's top areas.

Usage: python scripts/check_case_areas.py
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcher.classify import classify_answer  # noqa: E402
from matcher.config import DEFAULT_CONFIG, MatcherConfig  # noqa: E402
from matcher.filters import load_therapists  # noqa: E402
from matcher.therapist_profile import case_text  # noqa: E402


@dataclass(frozen=True)
class CaseAgreement:
    """The two sets of areas for one case. `predicted` is ordered best first."""

    case_id: str
    tags: tuple[str, ...]
    predicted: tuple[str, ...]

    @property
    def shared(self) -> tuple[str, ...]:
        """The hand tags that the classifier also found."""
        return tuple(tag for tag in self.tags if tag in self.predicted)


def compare_cases(config: MatcherConfig = DEFAULT_CONFIG) -> list[CaseAgreement]:
    """Classify every case and pair the result with its hand tags."""
    return [
        CaseAgreement(
            case["case_id"],
            tuple(case["areas"]),
            tuple(area.id for area in classify_answer(case_text(case), config).top_areas),
        )
        for therapist in load_therapists()
        for case in therapist["cases"]
    ]


def format_summary(results: Sequence[CaseAgreement]) -> str:
    """Summarise the agreement over all cases."""

    def line(label: str, count: int, total: int) -> str:
        return f"   {label:<48} {count:>3} of {total:<3} ({count / total:.0%})"

    cases = len(results)
    shared = sum(len(item.shared) for item in results)
    tags = sum(len(item.tags) for item in results)
    predicted = sum(len(item.predicted) for item in results)
    any_shared = sum(bool(item.shared) for item in results)
    all_found = sum(item.shared == item.tags for item in results)
    best_tagged = sum(item.predicted[0] in item.tags for item in results)
    return "\n".join(
        [
            f"Summary ({cases} cases)",
            line("Cases with at least one shared area", any_shared, cases),
            line("Cases with every hand tag found", all_found, cases),
            line("Cases whose best classifier area is a hand tag", best_tagged, cases),
            line("Hand tags found by the classifier", shared, tags),
            line("Classifier areas that are hand tags", shared, predicted),
        ]
    )


def format_cases(results: Sequence[CaseAgreement]) -> str:
    """Render one line per case."""
    lines = [f"{'Case':<10} {'Hand tags':<16} {'Classifier':<12} Shared"]
    lines += [
        f"{r.case_id:<10} {' '.join(r.tags):<16} {' '.join(r.predicted):<12} "
        f"{len(r.shared)} of {len(r.tags)}"
        for r in results
    ]
    return "\n".join(lines)


def main() -> None:
    """Print the agreement per case and overall."""
    results = compare_cases()
    print(f"{format_cases(results)}\n\n{format_summary(results)}")
    print(f"\nExperience scores use: {DEFAULT_CONFIG.case_area_source}")


if __name__ == "__main__":
    main()
