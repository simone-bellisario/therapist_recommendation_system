"""Match a patient to the top 3 therapists and explain each match.

Usage: python scripts/demo_match.py "I can't sleep. Work is too much." \
           --gender woman --psychotherapist yes --approach CBT
"""

from demo_top_areas import parse_command_line  # also makes the matcher package importable

from matcher.explain import explain_match
from matcher.match import MatchResult, TherapistMatch, match


def format_areas(result: MatchResult) -> str:
    """Render the patient's areas with their weights and evidence."""
    lines = ["Patient areas"]
    for area in result.classification.top_areas:
        lines.append(f"   {result.weights[area.id]:.3f}  {area.id:<3} {area.name}")
        lines += [f"             {item.score:.3f}  {item.sentence}" for item in area.evidence]
    return "\n".join(lines)


def format_exclusions(result: MatchResult) -> str:
    """Render the excluded therapists with every reason."""
    lines = [f"Excluded therapists ({len(result.excluded)})"]
    for item in result.excluded:
        reasons = "; ".join(reason.detail for reason in item.reasons)
        lines.append(f"   {item.therapist['id']}  {item.therapist['display_name']}: {reasons}")
    return "\n".join(lines)


def format_match(rank: int, item: TherapistMatch) -> str:
    """Render one therapist with scores, evidence and explanation."""
    lines = [
        f"{rank}. {item.therapist_id} {item.display_name}   S {item.score:.3f}   "
        f"T {item.area_match:.3f}   C {item.case_similarity:.3f}"
    ]
    lines += [
        f"   {area.area_id:<3} adds {area.contribution:.3f}  "
        f"({area.successful} of {area.finished} cases improved)"
        for area in item.areas
    ]
    if item.most_similar_case:
        case = item.most_similar_case
        lines.append(f"   Closest case {case.case_id} (similarity {case.similarity:.3f})")
    lines.append(f"   For the patient: {explain_match(item)}")
    return "\n".join(lines)


def format_result(result: MatchResult) -> str:
    """Render the whole result as plain text."""
    parts = [format_areas(result)] if result.weights else []
    parts.append(format_exclusions(result))
    if result.message:
        parts.append(result.message)
    if result.matches:
        parts.append(f"Top {len(result.matches)}")
    parts += [format_match(rank, item) for rank, item in enumerate(result.matches, start=1)]
    return "\n\n".join(parts)


def main() -> None:
    """Parse the command line and print the match."""
    answer, prefs = parse_command_line("Match a patient to the top 3 therapists.")
    print(format_result(match(answer, prefs)))


if __name__ == "__main__":
    main()
