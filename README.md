# Milestone 3 – Graph-RAG Formula 1 assistant

A Formula 1 assistant that answers questions from the Milestone 2 Neo4j knowledge graph and
explains the Milestone 1 podium model. The knowledge graph and the podium model supply the facts;
the language model only turns those facts into sentences.

## Setup

1. **Python 3.12** (TensorFlow, needed by the saved podium model, does not support 3.9 or 3.13+ here):
   ```bash
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Neo4j** with the Milestone 2 graph (51,113 nodes, 163,510 relationships), built with the
   Milestone 2 `Create_kg.py` from the CSVs in `data/`.
3. **Credentials**: `cp config.example.txt config.txt` and fill in `URI`, `USERNAME`, `PASSWORD`
   (optional `DATABASE`). `config.txt` is git-ignored, like any API key file.

## Repository layout

| Folder | Owner | Content |
|---|---|---|
| `preprocessing/` | Member 1 | intent classification (rules + embeddings), entity extraction |
| `retrieval/` | Member 2 | Cypher templates and the retriever ([retrieval/README.md](retrieval/README.md)) |
| `prediction/` | Member 2 | saved Milestone 1 model, input form spec, live SHAP, explanation prompt |
| `llm/` | Member 3 | grounded-answer prompt, model comparison |
| `session/`, `app.py` | Member 4 | session cache, Streamlit application |
| `evaluation/` | all | test sets and evaluation scripts |
| `tests/` | all | unit tests |

## Knowledge graph schema: unchanged

The application only **reads** the Milestone 2 graph. No label, relationship type, direction or
property was renamed, removed or added, and the graph was not extended. Every template is
checked against the Milestone 2 relationship list by `tests/test_retrieval.py`. Data that is not in
the graph, such as standings, is never added to it: the pre-race features below come from the
Milestone 1 CSVs.

## Question answering (retrieval, Member 2)

The language model never writes Cypher. Each `(intent, metric)` maps to one parameterised template;
the extracted entities are passed as `$parameters`. If the template returns no rows the assistant says
the knowledge graph has no data for that question, and the language model is not asked to fill the gap.
See [retrieval/README.md](retrieval/README.md) for the 32 templates, the output format and the scope notes.

### Questions that are refused

The `out_of_scope` intent answers that the assistant does not have the knowledge for:

- questions that are not about Formula 1;
- Formula 1 questions the graph cannot answer: lap times, sprint races, championship standings
  tables, practice sessions, weather, tyres, car specifications, salaries and team staff;
- seasons outside the data (before 1950 or after 2024): a clarification says the data covers 1950–2024.

Refusals show no retrieval trace. A message the classifier is not confident about is not refused; the
user is asked to rephrase. Pit-stop questions before 2011, Q3 questions before 2006 and qualifying
questions before 1994 are not refused either: they are answered with "no data", because the graph
does not record those facts.

Known gaps (listed in the error analysis): a sprint-race question naming a Grand Prix, or a weather
question about a race, can still be routed to race facts instead of being refused.

## Podium prediction (Member 2)

### Model

The saved Milestone 1 model is loaded from `prediction/artifacts/`; nothing is trained in the
application. It is the model the Milestone 1 notebook selected on validation PR-AUC: a shallow
neural network (2 hidden layers, 32 and 16 units) with its preprocessing (median imputation and
standard scaling fitted on 2003–2019). Its decision threshold of **0.19** was chosen on validation F1.

| Model (Milestone 1) | Validation PR-AUC | Test PR-AUC | Test F1 | Threshold |
|---|---|---|---|---|
| Logistic Regression | 0.736 | 0.719 | 0.676 | 0.39 |
| Random Forest | 0.723 | 0.692 | 0.667 | 0.28 |
| **Shallow neural network (deployed)** | **0.746** | 0.698 | 0.652 | **0.19** |

The local explanation is computed live for the row being scored, with the Milestone 1 explainer
setup: SHAP permutation explainer on the full preprocessing-plus-model probability, 50 training
rows as background and `max_evals = 2 × 19 + 1`. The seed is fixed, so the same row always gets the
same explanation.

### How the pre-race features are computed

The model uses the 19 Milestone 1 features (descriptions, units and valid ranges in
`prediction/features.py`):

| Group | Features |
|---|---|
| Grid & qualifying | grid after penalties, pit-lane start, qualifying gap to pole (%), lap-time / qualifying flags, grid minus qualifying position |
| Standings before the race | driver points and wins, team wins, "already in the standings" flags |
| Recent form | driver and team podium rate and average finish over the last 5 starts/races, no-history flags |
| Reliability | team mechanical-retirement rate (last 10 races), driver finishing rate (last 10 starts) |

They come from the Milestone 1 CSVs with the Milestone 1 cleaning and leakage rules, never from the
graph:

- **Standings** are shifted to "before this race": the values after the previous round of the same
  season (0 and "not yet ranked" at round 1).
- **Form and reliability** use only races with a date strictly before the scored race
  (`merge_asof(..., allow_exact_matches=False)`). Team values sum both cars per race first, so a
  teammate's result in the same race cannot leak.
- **Grid and qualifying** are the final pre-race grid and the completed qualifying session.

The Milestone 1 notebook wrote these values for every driver-race of 2003–2024 to
`prediction/artifacts/prerace_features.csv`. When the chat names a driver and a race, the prediction
view is pre-filled from that table. Values named in the message, such as a grid slot, override it, and
fields with no value use the training median and are shown in gray.

### Manual input

Each feature has a type (whole number, decimal or yes/no), a unit, help text and a valid range: the
range observed over 2003–2024, widened to natural bounds (rates 0–1, positions from 1). A missing or
out-of-range value, or an inconsistent pair (a qualifying gap without a lap time), is refused with a
clear message and no probability is returned. A value may be blank only where Milestone 1 itself
has blanks: no qualifying lap time, or a driver's or team's first race.

### Explanation

The explanation prompt receives the feature values, the strongest positive and negative local SHAP
contributions (in percentage points), the Milestone 1 global SHAP importance and pre-race graph facts:
the driver's record at the circuit, the team's reliability over its last 20 entries, the driver's
last five results and his season so far. All facts come from races dated strictly before the scored
race. The actual result is shown in the prediction view but never given to the language model. The
prompt asks for plain language and forbids causal wording ("the model relies on…", never
"because of…"). If the language model call fails, a fixed wording built from the same numbers is
shown with "API connection error".

## Evaluation

```bash
python -m pytest tests/ -v                          # unit tests (live tests need Neo4j)
python -m evaluation.eval_intent                    # intent classifiers (Member 1)
python -m evaluation.eval_retrieval                 # QA test set + error analysis by stage (Member 2)
python -m evaluation.eval_retrieval --method rules
python -m evaluation.eval_prediction                # prediction explanation cases (Member 2)
```

- `evaluation/qa_test_set.json`: 50 question-answering items covering 4 per retrieval intent,
  ambiguous names, clarification answers, follow-ups, out-of-scope questions, empty results and
  prediction routing. The gold facts are the rows of the correct template at evaluation time, not
  hand-written numbers.
- `evaluation/prediction_cases.json`: 10 driver-and-race cases, including predicted podiums,
  predicted non-podiums, a false positive, two false negatives and manual entries (one invalid).
- Results are written to `evaluation/results/`.

## Running the application

_Member 4: `streamlit run app.py` and the views._

## Report

_To be linked._
