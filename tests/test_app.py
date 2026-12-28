"""The Streamlit app: intake page, results page and testing section."""

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from matcher.intake import OPEN_QUESTION, QUESTIONS
from tests.test_match import DIAGNOSTIC_TERMS, STRESS_AND_SLEEP

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def submit(text, gender="no_preference", psychotherapist="not_sure", approaches=()):
    """Fill in the intake page and press the button."""
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.text_area[0].set_value(text)
    app.radio[0].set_value(gender)
    app.radio[1].set_value(psychotherapist)
    app.multiselect[0].set_value(list(approaches))
    app.button[0].click().run()
    assert not app.exception
    return app


def patient_texts(app):
    """Return every text above the testing section, in page order."""
    values = (getattr(item, "value", None) for item in app.main)
    texts = [value for value in values if isinstance(value, str)]
    return texts[: texts.index("How this was decided")]


def test_intake_shows_every_question_and_the_note():
    app = AppTest.from_file(APP, default_timeout=120).run()
    shown = [app.text_area[0].label, *(item.label for item in (*app.radio, *app.multiselect))]
    assert shown == [OPEN_QUESTION, *(question.text for question in QUESTIONS)]
    assert "not for real patients or emergencies" in app.info[0].value


def test_results_show_three_therapists_without_ids_or_diagnostic_terms():
    app = submit(STRESS_AND_SLEEP)
    texts = patient_texts(app)
    assert texts[0] == "Your therapists"
    assert sum(text.startswith(("Experience", "Some experience")) for text in texts) == 3
    shown = " ".join(texts).lower()
    assert not [term for term in DIAGNOSTIC_TERMS if term in shown]
    assert not re.search(r"\b(a\d{2}|x1|t\d{3})\b", shown)


def test_few_matches_show_the_reason():
    app = submit(STRESS_AND_SLEEP, gender="non_binary", approaches=["CBT"])
    assert patient_texts(app)[0] == "No therapist found"
    assert "No therapist matches" in app.warning[0].value


@pytest.mark.parametrize("text", ["", "Help me"])
def test_short_answer_stays_on_the_intake_page(text):
    app = submit(text)
    assert "too short" in app.error[0].value
    assert app.text_area[0].value == text


def test_excluded_therapists_are_not_shown():
    app = submit(STRESS_AND_SLEEP, gender="woman")
    shown = " ".join(str(getattr(item, "value", "")) for item in app.main)
    assert "Giulia Rinaldi" in shown
    assert "Marco Bassi" not in shown
    assert "Excluded" not in shown


def test_going_back_keeps_the_answers():
    app = submit(STRESS_AND_SLEEP, gender="woman", approaches=["CBT"])
    assert app.button[0].label == "Back to my answers"
    app.button[0].click().run()
    assert app.text_area[0].value == STRESS_AND_SLEEP
    assert app.radio[0].value == "woman"
    assert app.multiselect[0].value == ["CBT"]
