# Graph-RAG Formula 1 Assistant (Milestone 3)

Team 16. An end-to-end Graph Retrieval-Augmented Generation (Graph-RAG) assistant that answers Formula 1 questions from the Milestone 2 Neo4j knowledge graph and explains the Milestone 1 podium-prediction model.

> Status: repository layout only. Sections below are filled in as the parts are implemented.

## Team and ownership

| Member | Part | Folders |
|---|---|---|
| 1 | Intent classification and entity extraction | `preprocessing/`, `evaluation/eval_intent.py`, `evaluation/intent_test_set.csv` |
| 2 | Graph retrieval and podium prediction | `retrieval/`, `prediction/`, `evaluation/eval_qa.py` |
| 3 | Language model (LLM) layer | `llm/`, `evaluation/eval_llm.py` |
| 4 | Session state and integration | `session/`, `app.py` |

## Repository layout

```
app.py                Streamlit application
preprocessing/        intent classification and entity extraction
retrieval/            Cypher templates and Neo4j client
prediction/           saved model loading, features, SHAP/LIME
llm/                  prompts and model clients
session/              entity cache and per-turn log
evaluation/           test sets and evaluation scripts
tests/                unit tests
data/                 Milestone 1 CSVs
models/               saved Milestone 1 model and preprocessing
```

## How to run

_To be written._

## Required statements

- **Pre-race features:** _how they are computed (to be written)._
- **Graph schema:** the Milestone 2 schema is unchanged.
- **Refused questions:** _which kinds of questions are refused (to be written)._

## Report

_Link to be added._
