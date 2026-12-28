"""Show the eligible therapists and the top taxonomy areas for a patient.

Usage: python scripts/demo_top_areas.py "I can't sleep. I argue with my partner every day." \
           --gender woman --psychotherapist yes --approach CBT --approach EMDR
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcher.classify import Classification, classify_answer  # noqa: E402
from matcher.filters import FilterResult, filter_therapists, load_therapists  # noqa: E402
from matcher.intake import (  # noqa: E402
    APPROACH_QUESTION,
    GENDER_QUESTION,
    NO_PREFERENCE,
    PSYCHOTHERAPIST_QUESTION,
    PatientPreferences,
    approaches_from_answer,
)


def format_filters(result: FilterResult) -> str:
    """Render the eligible therapists and the exclusion reasons as plain text."""
    lines = [f"Eligible therapists ({len(result.eligible)})"]
    lines += [
        f"   {item['id']}  {item['display_name']} ({', '.join(item['approaches'])})"
        for item in result.eligible
    ]
    if result.message:
        lines.append(f"\n{result.message}")
    lines.append(f"\nExcluded therapists ({len(result.excluded)})")
    for item in result.excluded:
        reasons = "; ".join(reason.detail for reason in item.reasons)
        lines.append(f"   {item.therapist['id']}  {item.therapist['display_name']}: {reasons}")
    return "\n".join(lines)


def format_result(result: Classification) -> str:
    """Render the sentences, their areas and the final ranking as plain text."""
    if not result.sentences:
        return "No sentence of at least 3 words found."
    lines = ["Sentences and their top areas"]
    for number, item in enumerate(result.sentences, start=1):
        lines.append(f"\n{number}. {item.sentence}")
        lines += [f"   {area.score:.3f}  {area.id:<3} {area.name}" for area in item.areas]
    lines.append("\nTop areas for this answer")
    for rank, area in enumerate(result.top_areas, start=1):
        lines.append(f"\n{rank}. {area.id} {area.name} (total {area.score:.3f})")
        lines += [f"   {item.score:.3f}  {item.sentence}" for item in area.evidence]
    return "\n".join(lines)


def build_parser(description: str) -> argparse.ArgumentParser:
    """Define the command line. Intake flags left out filter nothing."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("answer", help="the patient's answer, in quotes")
    parser.add_argument(
        "--gender",
        choices=GENDER_QUESTION.values,
        default=NO_PREFERENCE,
        help=f"{GENDER_QUESTION.text} (default: %(default)s)",
    )
    parser.add_argument(
        "--psychotherapist",
        choices=PSYCHOTHERAPIST_QUESTION.values,
        default="not_sure",
        help=f"{PSYCHOTHERAPIST_QUESTION.text} (default: %(default)s)",
    )
    parser.add_argument(
        "--approach",
        action="append",
        choices=APPROACH_QUESTION.values,
        metavar="NAME",
        help=f"{APPROACH_QUESTION.text} Repeat for several. "
        f"One of: {', '.join(APPROACH_QUESTION.values)}",
    )
    return parser


def parse_command_line(description: str) -> tuple[str, PatientPreferences]:
    """Return the patient's answer and intake preferences."""
    parser = build_parser(description)
    args = parser.parse_args()
    try:
        approaches = approaches_from_answer(args.approach or [])
    except ValueError as error:
        parser.error(str(error))
    return args.answer, PatientPreferences(args.gender, args.psychotherapist, approaches)


def main() -> None:
    """Parse the command line, then print the filter result and the classification."""
    answer, prefs = parse_command_line(
        "Show the eligible therapists and the top taxonomy areas for a patient."
    )
    print(format_filters(filter_therapists(load_therapists(), prefs)))
    print(f"\n{format_result(classify_answer(answer))}")


if __name__ == "__main__":
    main()
