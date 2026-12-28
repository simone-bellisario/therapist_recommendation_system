# Therapist Recommendation System

A prototype that recommends therapists based on what a person writes about their situation, in their own words. It uses sentence embeddings, not generative AI, and shows the evidence behind every recommendation based on therapists' case history.

> **Please note that this is only a demo!** All therapists and cases are invented and the project does not detect risks. For example, an answer that mentions suicide, self-harm or violence is matched like any other.
>
> **Important:** do not use it with real patients and do not use it for any type of health advice. If you or someone else is in danger, call your local emergency number (112 in Europe).

## The problem

I have been trying to find a therapist on online platforms and I found the experience immensely frustrating for one main reason: the matching system was just not working. I would fill the survey, including the open text parts, in a complete and precise way, but matches seemed completely random and I got the feeling that they were based mostly on availability rather than on my needs and the therapists' case history. On top of that, some of the matches seemed to be based on keywords. For example, if I described an area I wanted to work on, I got matched with a therapist who had that area simply listed as a keyword among the areas they worked with, but there was no mention of that area in their training, expertise, approach or case history. This means that these recommendation engines would allow a therapist to just add random areas to increase their matches, regardless of their case history.

Looking at the general public, another issue is that people know what they are going through, but not what it means in concrete therapy goals. For example, therapist profiles use professional terms, while people describe their lives: "I lie awake worrying about deadlines", not "stress-related sleep difficulties".

Filters and keywords don't close that gap, and a ranking without reasons is hard to trust. This project explores one question:

**Can we match people to therapists from their own words, and explain each match in plain language?**

## Why it matters

Research on psychotherapy shows that who a person sees, and how well that fits them, makes a measurable difference. Each finding below shaped a design choice in this project.

| Finding | Design choice |
| --- | --- |
| **The relationship predicts results.** Across 295 studies with more than 30,000 patients, a stronger working alliance between patient and therapist went with better outcomes (r = .278) (Flückiger et al., 2018). | Matching aims at fit, not only at availability. |
| **Therapists differ in their results.** Differences between therapists' outcomes are a robust finding, although their size varies a lot between studies and settings (Johns et al., 2019). | Who a person is matched with matters, so the choice deserves care. |
| **Strengths are specific to problem areas.** In a randomised trial with 218 patients analysed and 48 therapists, patients matched to therapists with a measured track record in their main problem areas improved more than patients assigned as usual (d = 0.75 on general impairment) (Constantino et al., 2021). | Experience is scored per area and based on past cases and outcomes. |
| **Preferences matter.** Across 53 studies and more than 16,000 clients, giving people the kind of therapy they prefer went with fewer dropouts (odds ratio 1.79) and better outcomes (d = 0.28) (Swift et al., 2018). | Preferences for gender, psychotherapy and type of therapy act as filters. |
| **Self-declared specialties don't tell therapists apart.** On one page of a large US therapist directory, about 9 in 10 therapists listed anxiety and depression among their priorities (Psychology Today, checked December 2026; the figures change over time). | Experience comes from cases, not from tick-boxes. |

The trial by Constantino et al. matched on patients' measured outcomes, collected with a commercial questionnaire. This prototype uses invented case records instead and only borrows the principle: match on evidence of what a therapist has actually helped with.

## The solution

The person answers one open question and three optional preferences: therapist gender, psychotherapist or not, and type of therapy. The system then works in four steps.

1. **Understand the answer.** Each sentence is compared with 30 areas, such as sleep, grief or work stress. Each area has a definition and 10 example sentences. The 3 areas with the highest total scores become the person's profile.
2. **Filter the therapists.** Therapists who don't meet the preferences are excluded, and so are those who refer an area that stands out in the answer to colleagues. Filters are never relaxed silently.
3. **Score the rest.** The score combines experience in the person's areas with similarity to past successful cases.
4. **Explain the top 3.** Each recommendation gets a short explanation without area codes or diagnostic terms.

**Note:** I wanted the process to be controllable and explainable, so no generative AI is involved in understanding the answers, and I relied on sentence embeddings and semantic similarity, based on a list of areas written for this project. The list is not a validated instrument.

### Example

> I can't sleep because of work stress. My boss keeps piling on tasks and I lie awake at night worrying about deadlines.

The main areas found are work and exhaustion (54%), worry and tension (24%) and sleep (22%). The first recommendation is Giulia Rinaldi:

> Experience with stress and exhaustion at work (4 of 6 cases improved). Also some experience with sleep problems. Most similar past case: Woman in her thirties, recently promoted to team lead, sleeping four hours a night and having sudden moments of intense fear before meetings.

### How the score works

`S = 0.5 × T + 0.5 × C`

- **T, area match:** the therapist's experience in the person's top 3 areas, weighted by how strongly each area appears in the answer.
- **C, case similarity:** the average similarity between the full answer and the therapist's 3 closest successful cases.

With `n` finished cases in an area and `s` successful ones, experience is `(s + 1) / (n + 2) × min(s / 5, 1)`. It is 0 with fewer than 3 finished cases, so one lucky result doesn't look like expertise. A case is successful if therapy was completed and the person improved.

All settings are in `matcher/config.py`.

## What I know so far

I ran the classifier on the 83 invented cases and compared its top 3 areas with the hand-assigned ones:

| Measure | Result |
| --- | --- |
| Cases with at least one area in common | 79 of 83 (95%) |
| Hand-assigned areas found | 105 of 158 (66%) |
| Classifier areas that were also hand-assigned | 105 of 249 (42%) |

For this reason, therapist experience uses the hand-assigned areas. These numbers describe the classifier, not the quality of the recommendations, which has not been evaluated yet. An actual tuning and evaluation should be done with real data.

## Limitations

- **Not clinically validated.** No clinician has reviewed the system or its list of areas.
- **Small, invented data.** There are 10 therapists and 83 cases, so many experience scores are 0.
- **Imperfect areas.** The classifier sometimes picks a wrong area, and it does not capture severity.
- **Untuned settings.** Values such as the 50/50 score split are starting points.
- **English only.** The embedding model is multilingual, but the example sentences and sentence splitting are English.
- **Past cases are shown among the results.** I did this only to show how the matching works; a real use of this feature should be much more generic and comply with privacy regulations.

**Next steps:** label a set of test answers, tune the settings on part of it, and evaluate the recommendations on the rest.

## Run it

You need Python 3.11, 3.12 or 3.13. On a Mac, you also need an Apple silicon chip.

From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. The first search downloads the embedding model (about 1 GB). The results page also has a "How this was decided" section with the areas, sentences and scores.

To use the command line instead:

```bash
python scripts/demo_match.py "I can't sleep. Work is too much." --gender woman --psychotherapist yes
```

To run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project structure

| Path | Contents |
| --- | --- |
| `streamlit_app.py` | The app |
| `matcher/` | Classification, filters, matching and explanations |
| `data/` | Areas, invented therapists, wording and cached vectors |
| `scripts/` | Command-line demos and checks |
| `tests/` | Automated tests |
| `eval/` | Reserved for the evaluation, empty for now |

A few files are placeholders for later steps, such as `scripts/evaluate.py` and `scripts/tune_thresholds.py`.

## Sources and license

The areas, their definitions and the example sentences were written for this project. The Bern Inventory of Treatment Goals (Grosse Holtforth & Grawe, 2002) was background reading. See [DATA_LICENSES.md](DATA_LICENSES.md) for all sources.

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE). You can use, change and share it for noncommercial purposes only. It comes as is, without warranty or liability, as far as the law allows.

## References

- Constantino, M. J., Boswell, J. F., Coyne, A. E., Swales, T. P., & Kraus, D. R. (2021). Effect of matching therapists to patients vs assignment as usual on adult psychotherapy outcomes: A randomized clinical trial. *JAMA Psychiatry, 78*(9), 960–969. https://jamanetwork.com/journals/jamapsychiatry/fullarticle/2780658
- Flückiger, C., Del Re, A. C., Wampold, B. E., & Horvath, A. O. (2018). The alliance in adult psychotherapy: A meta-analytic synthesis. *Psychotherapy, 55*(4), 316–340. https://doi.org/10.1037/pst0000172
- Grosse Holtforth, M., & Grawe, K. (2002). Bern Inventory of Treatment Goals: Part 1. Development and first application of a taxonomy of treatment goal themes. *Psychotherapy Research, 12*(1), 79–99. https://doi.org/10.1080/713869618
- Johns, R. G., Barkham, M., Kellett, S., & Saxon, D. (2019). A systematic review of therapist effects: A critical narrative update and refinement to Baldwin and Imel's (2013) review. *Clinical Psychology Review, 67*, 78–93. https://doi.org/10.1016/j.cpr.2018.08.004
- Psychology Today. (n.d.). *Find a therapist: Therapists in New York, NY*. Retrieved December 2026, from https://www.psychologytoday.com/us/therapists/ny/new-york
- Swift, J. K., Callahan, J. L., Cooper, M., & Parkin, S. R. (2018). The impact of accommodating client preference in psychotherapy: A meta-analysis. *Journal of Clinical Psychology, 74*(11), 1924–1937. https://doi.org/10.1002/jclp.22680
