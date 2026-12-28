"""Streamlit entrypoint. UI only: all matching logic lives in the matcher package."""

import re
from dataclasses import dataclass

import streamlit as st

from matcher.config import DEFAULT_CONFIG
from matcher.explain import explain_match
from matcher.filters import Therapist, load_therapists
from matcher.intake import (
    APPROACH_QUESTION,
    GENDER_QUESTION,
    NO_PREFERENCE,
    OPEN_QUESTION,
    PSYCHOTHERAPIST_QUESTION,
    PatientPreferences,
    Question,
    approaches_from_answer,
)
from matcher.match import MatchResult, TherapistMatch, match

SHOWN_MATCHES = 3
DEMO_NOTE = (
    "This is a demo with invented therapists. It is not for real patients or emergencies, "
    "and nobody checks what you write here. If you or someone else is in danger, "
    "call your local emergency number (112 in Europe)."
)


@dataclass(frozen=True)
class Answers:
    """What the patient entered, kept so that going back does not clear the form."""

    text: str = ""
    gender: str = NO_PREFERENCE
    psychotherapist: str = "not_sure"
    approaches: tuple[str, ...] = ()


def plain(text: str) -> str:
    """Escape Markdown, so that a patient's words are shown exactly as written."""
    return re.sub(r"([^\w\s])", r"\\\1", text, flags=re.ASCII)


def labels(question: Question) -> dict[str, str]:
    """Map the stored values of a question to the text shown to the patient."""
    return {option.value: option.label for option in question.options}


def choose_one(question: Question, current: str) -> str:
    """Show a question with a single answer."""
    return st.radio(
        question.text,
        question.values,
        index=question.values.index(current),
        format_func=labels(question).get,
        horizontal=True,
    )


def choose_approaches(current: tuple[str, ...]) -> list[str]:
    """Show the types of therapy. Leaving the field empty means no preference."""
    names = labels(APPROACH_QUESTION)
    selected = st.multiselect(
        APPROACH_QUESTION.text,
        [value for value in APPROACH_QUESTION.values if value != NO_PREFERENCE],
        default=current,
        format_func=names.get,
        placeholder=names[NO_PREFERENCE],
    )
    with st.expander("What do these types of therapy mean?"):
        for option in APPROACH_QUESTION.options:
            if option.description:
                st.markdown(f"**{option.label}**  \n{option.description}")
    return selected


def show_intake() -> None:
    """Show the questions. A usable answer opens the results page."""
    answers = st.session_state.get("answers", Answers())
    st.title("Find a therapist")
    st.info(DEMO_NOTE)
    with st.form("intake", border=False):
        text = st.text_area(OPEN_QUESTION, value=answers.text, height=180)
        gender = choose_one(GENDER_QUESTION, answers.gender)
        psychotherapist = choose_one(PSYCHOTHERAPIST_QUESTION, answers.psychotherapist)
        approaches = choose_approaches(answers.approaches)
        submitted = st.form_submit_button("Find therapists", type="primary")
    if not submitted:
        return
    prefs = PatientPreferences(gender, psychotherapist, approaches_from_answer(approaches))
    with st.spinner("Looking for therapists. The first search can take a few minutes."):
        # Every eligible therapist is ranked, so that the testing section can list them all
        result = match(text, prefs, top_k=len(load_therapists()))
    if not result.weights:
        st.error(result.message)
        return
    st.session_state.answers = Answers(text, gender, psychotherapist, tuple(approaches))
    st.session_state.result = result
    st.rerun()


def show_match(item: TherapistMatch, therapist: Therapist) -> None:
    """Show one recommended therapist to the patient."""
    role = "Psychotherapist" if therapist["is_psychotherapist"] else "Not a psychotherapist"
    with st.container(border=True):
        st.subheader(item.display_name, anchor=False)
        st.caption(f"{role}. Works with: {', '.join(therapist['approaches'])}.")
        st.write(explain_match(item))


def show_areas(result: MatchResult) -> None:
    """Show the areas found, with the sentences behind them."""
    st.subheader("Areas found in the answer", anchor=False)
    st.caption("The weight is the area's share of the total score of the areas below.")
    for area in result.classification.top_areas:
        st.markdown(f"**{area.id} {area.name}**, weight {result.weights[area.id]:.0%}")
        st.table(
            [
                {"Sentence": plain(item.sentence), "Similarity": f"{item.score:.3f}"}
                for item in area.evidence
            ],
            hide_index=True,
        )


def score_row(rank: int, item: TherapistMatch) -> dict[str, str]:
    """Return one line of the score table."""
    areas = [
        f"{area.area_id}: {area.successful} of {area.finished} improved, "
        f"adds {area.contribution:.3f}"
        for area in item.areas
    ]
    case = item.most_similar_case
    return {
        "Rank": str(rank),
        "Therapist": item.display_name,
        "Score": f"{item.score:.3f}",
        "Area match": f"{item.area_match:.3f}",
        "Case similarity": f"{item.case_similarity:.3f}",
        "Cases per area": "; ".join(areas) or "none",
        "Closest case": f"{case.case_id} ({case.similarity:.3f})" if case else "none",
    }


def show_scores(result: MatchResult) -> None:
    """Show the scores of every therapist who was not excluded."""
    st.subheader("Therapist scores", anchor=False)
    if not result.matches:
        st.write("No therapist was left to score.")
        return
    beta = DEFAULT_CONFIG.beta
    st.caption(
        f"Score = {beta:g} × area match + {1 - beta:g} × case similarity. "
        f"The patient sees the first {SHOWN_MATCHES}. "
        f"An area with fewer than {DEFAULT_CONFIG.min_cases} finished cases adds 0."
    )
    st.table(
        [score_row(rank, item) for rank, item in enumerate(result.matches, start=1)],
        hide_index=True,
    )


def show_decision(result: MatchResult) -> None:
    """Show the evidence behind the result. For testing, not for patients."""
    with st.container(border=True):
        st.header("How this was decided", anchor=False)
        st.caption("For testing and the portfolio. A patient would not see this section.")
        show_areas(result)
        show_scores(result)


def show_results(result: MatchResult) -> None:
    """Show the recommended therapists, then the evidence in a separate section."""
    therapists = {item["id"]: item for item in load_therapists()}
    shown = result.matches[:SHOWN_MATCHES]
    if st.button("Back to my answers", icon=":material/arrow_back:"):
        del st.session_state.result
        st.rerun()
    st.title("Your therapists" if shown else "No therapist found")
    st.info(DEMO_NOTE)
    if result.message:
        st.warning(result.message)
    for item in shown:
        show_match(item, therapists[item.therapist_id])
    st.divider()
    show_decision(result)


st.set_page_config(page_title="Therapist matching")
if "result" in st.session_state:
    show_results(st.session_state.result)
else:
    show_intake()
