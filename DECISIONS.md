# Decision log

Newest first. Copy the template for each decision.

## Template

### YYYY-MM-DD: Title

- **Decision:**
- **Why:**
- **Alternatives considered:**

### 2026-12-28: Our own list of areas

- **Decision:** replace the previous 26 areas with 30 written for this project, with new names, definitions, groups and tags (`areas_v2.json`).
- **Why:** the names, definitions and structure are now the project's own, in everyday language, and can be shared.
- **Cost:** 11 of the 30 areas have no therapist with enough cases for an experience score, against 8 of 26 before.
- **Alternatives considered:** ICPC-3, ICD-11 and ICF, and CLICC. Their terms are unclear or don't allow adapting them, or they fit therapy less well.

### 2026-12-28: Problems mentioned once

- **Decision:** a sentence's best area also excludes the therapists who refer it on when it leads the second area by at least 0.05 (`referral_clear_lead`), even outside the top 3 areas.
- **Why:** with 30 areas, a problem mentioned once in a longer answer often misses the top 3. On 18 answers written to choose this value, the rule found all 8 real mentions and made 1 false exclusion. Without it, 3 of 8 were found.
- **Alternatives considered:** a lead of 0.08 or more, which avoided the false exclusion but missed 1 or 2 real mentions.

### 2026-12-27: Embedding model

- **Decision:** use `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`, configurable in `matcher/config.py`.
- **Why:** it is free, Apache 2.0 licensed and downloads without a login or token.
- **Alternatives considered:** `google/embeddinggemma-300m`, which requires a Hugging Face login and token.

### 2026-12-27: Areas per sentence

- **Decision:** each sentence supports its 2 best areas. Third matches count only when an answer would otherwise get fewer than 3 areas.
- **Why:** scores are summed, so with 3 areas per sentence weak third matches pushed Sleep out of the top 3 of a demo answer, although it was the strongest single match.
- **Alternatives considered:** 3 areas per sentence, with or without a minimum score of 0.35.

### 2026-12-27: Areas of past cases

- **Decision:** experience scores use the hand tags (`case_area_source = "tags"`).
- **Why:** the classifier finds 66% of the hand tags, and 42% of its areas are hand tags (`scripts/check_case_areas.py`).
- **Alternatives considered:** the classifier's top areas, available as `case_area_source = "classifier"`.

### 2026-12-27: Referral areas

- **Decision:** referral areas are tagged by hand (`practice.refer_on_areas`). One excludes a therapist only when it holds at least 20% of the patient's weight (`referral_min_weight`) and, in some sentence, scores within 0.05 of that sentence's best area (`referral_max_gap`).
- **Why:** the classifier missed some referral areas and invented others. Any top 3 area excluding was too eager: "I drink every evening" excluded the addiction specialist over a distant match with eating. On 28 answers written to choose these values, the rule kept all 16 real mentions of the tagged areas and cut false ones from 11 to 4. This was measured with the previous 26 areas and has not been repeated. Both limits are loose on purpose, because a missed referral is worse than a needless exclusion.
- **Not tagged, so nothing excludes on these yet:**
  - Severe depression (T002): areas have no severity, and T002 stays eligible for low mood.
  - Couples work (T005, T007, T010): they refer on couples therapy, not everyone with a relationship problem.
  - Detoxification (T006) and medically unstable low weight (T007): only a severe form of an area they do treat.
  - Domestic violence (T002), acute crises (T003), long-term personality work and adolescents (T010): no area covers them.
- **Alternatives considered:** classifying the `refer_on` text; a cutoff on the best sentence score, which separated real from false mentions less well; a weight cutoff alone, which left 9 false ones.

## Open

- Matching rules: negation, F1 target and question weights
