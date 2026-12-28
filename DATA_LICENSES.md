# Data sources and licences

Every source is recorded here before it is used.

| Source | Licence | How it is used | Status |
| --- | --- | --- | --- |
| CounselChat | Labelled MIT; the website's own terms are not confirmed | Planned: patient-style and therapist-style texts for development | Not downloaded. Do not commit or publish its sentences until permission is confirmed |
| Areas and definitions | Own work | The areas that answers and cases are matched on | 30 areas in `data/taxonomy/areas_v2.json` |
| Synthetic therapist profiles and cases | Own work | The therapists to match against | 10 profiles in `data/therapists/therapists_v1.json` |
| Therapy approaches and descriptions | Own work | Intake question and therapist filter | 11 approaches in `data/vocab/approaches_v1.json` |
| Patient wording | Own work | Plain words for areas and case terms in explanations | `data/vocab/patient_wording_v1.json` |
| Prototype sentences | Own work | Area prototypes | English sentences in `data/taxonomy/areas_v2.json` |

- The areas were written for this project and are not a validated instrument. The Bern Inventory of Treatment Goals (Grosse Holtforth & Grawe, 2002) was background reading. Its wording and structure are not reproduced.
- The areas, prototypes, therapists and cases are synthetic, written for this project.

The embedding model is [paraphrase-multilingual-mpnet-base-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2) (Apache 2.0). It is downloaded at first use and is not stored in this repository.
