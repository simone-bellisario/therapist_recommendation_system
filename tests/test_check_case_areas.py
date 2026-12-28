"""The summary of the case area consistency check."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_case_areas import CaseAgreement, format_cases, format_summary  # noqa: E402

RESULTS = [
    CaseAgreement("A", ("A01", "A03"), ("A03", "A01", "A27")),
    CaseAgreement("B", ("A13",), ("A10", "A15", "A13")),
    CaseAgreement("C", ("A27",), ("A10", "A15", "A13")),
]


def test_summary_counts():
    counts = [line.split("(")[0].split()[-3:] for line in format_summary(RESULTS).splitlines()[1:]]
    assert counts == [
        ["2", "of", "3"],
        ["2", "of", "3"],
        ["1", "of", "3"],
        ["3", "of", "4"],
        ["3", "of", "9"],
    ]


def test_every_case_gets_a_line():
    lines = format_cases(RESULTS).splitlines()
    assert len(lines) == 4
    assert lines[1].endswith("2 of 2")
