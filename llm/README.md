# LLM layer (Member 3)

This folder answers a Formula 1 question from retrieved rows. It does not write Cypher and it does not see the query.

The work here is:

1. The grounded-answer prompt (Persona, Context, Task).
2. Comparison of three Groq models on the same prompt and the same rows.
3. Zero-shot versus few-shot prompting.
4. Evaluation metrics.
5. A before-and-after prompt improvement.

```
question → preprocessing → retrieval → grounded prompt → three Groq models
```

CSV results in `llm/results/` are preliminary. Neo4j was not running on this machine. The official numbers use the same scripts with `--source neo4j`. Gold facts are the rows the active retriever returns.

## Models

| id | family | size |
|---|---|---|
| `openai/gpt-oss-120b` | OpenAI gpt-oss | 120B |
| `qwen/qwen3.8-27b` | Qwen | 27B |
| `allam-2-7b` | ALLaM | 7B |

`GROQ_API_KEY` is read from the environment or from `.env`. The key is never printed. `.env` is git-ignored.

## Prompts

`baseline` is Persona, Context, and Task. The task says to use only the rows, quote numbers exactly, and state the scope.

`improved` is the same prompt plus a checklist copied from the row. It was added after the first run, because models answered the asked number and skipped other numbers in the same row. The checklist is not a new fact.

Few-shot puts two invented examples in the system message. Zero-shot omits them. The user message always ends with the real question.

## Ask one question

From the repository root:

```
.\.venv\Scripts\python.exe -m llm.ask --source csv --shot both --show-prompt "How many wins did Hamilton have in 2020?"
```

Prints the question, the intent, the entities, the retrieved rows, each model's answer, the latency, and the token counts. `--show-prompt` prints the full prompt.

| flag | meaning |
|---|---|
| `--source csv` | temporary facts from `data/*.csv` (default) |
| `--source neo4j` | Member 2's `Retriever`. Needs `config.txt`. |
| `--method rules` | rule classifier (default). The embedding classifier needs SciPy, which this PC blocks. |
| `--shot zero` / `few` / `both` | prompting style |
| `--version baseline` | prompt before the improvement |
| `--version improved` | checklist prompt (default) |

Chat commands: `/zero` `/few` `/both` `/cache` `/quit`.

The model is not called for a clarification, a low-confidence question, an out-of-scope refusal, an empty retrieval, or a podium-prediction handoff. If the Groq call fails, the only error text is `API connection error`, and the reply falls back to the retrieved rows.

## Evaluation

```
.\.venv\Scripts\python.exe -m llm.evaluate --source csv --version baseline --shot both
.\.venv\Scripts\python.exe -m llm.evaluate --source csv --version improved --shot both
.\.venv\Scripts\python.exe -m llm.rescore_v2
```

Uses Member 2's `evaluation/qa_test_set.json` and the rules classifier. Calls are cached in `calls.jsonl`, so a stopped run resumes and does not repeat finished calls. API errors are left out of the means.

`rescore_v2` scores the saved answers again. It does not change `summary.json` or `calls.jsonl`, and it does not call Groq.

### Metrics

A preprocessing or retrieval failure is not an LLM error.

| Score | What it measures | Where it is stored |
|---|---|---|
| Context completeness | Every name and number in the retrieved row appears in the answer. This is the original correctness. | `summary.json` field `correctness` |
| Answer correctness | The names and values that answer the question. A wins answer does not fail because races entered was left out. | `summary_v2.json` |
| Faithfulness (original) | No extra number and no extra driver surname. | `summary.json` field `faithfulness` |
| Faithfulness (associations) | The original check, plus a number placed next to the wrong person or the wrong metric. | `summary_v2.json` |
| Out-of-scope refusal | The classifier refused, and no model was called. | `summary.json` |
| Latency and tokens | Mean time, mean input tokens, mean output tokens. | `summary.json` |

### Measured results (preliminary CSV)

52 test items. 44 passed preprocessing and retrieval (0.85). Out-of-scope refusal was 0.80 (4 of 5). Models were scored on the 33 items that returned rows. Zero API errors.

Original metric. "Correctness" here is context completeness.

Baseline prompt:

| Model | Prompting | Correctness | Faithfulness | Mean latency ms | Mean input tokens | Mean output tokens |
|---|---|---:|---:|---:|---:|---:|
| ALLaM 7B | zero-shot | 0.15 | 0.76 | 1037.12 | 545.42 | 79.18 |
| ALLaM 7B | few-shot | 0.15 | 0.67 | 3929.07 | 942.42 | 92.39 |
| gpt-oss 120B | zero-shot | 0.06 | 0.91 | 597.94 | 515.91 | 87.82 |
| gpt-oss 120B | few-shot | 0.18 | 0.88 | 588.69 | 832.91 | 86.00 |
| Qwen 27B | zero-shot | 0.30 | 0.97 | 844.16 | 494.33 | 64.18 |
| Qwen 27B | few-shot | 0.45 | 0.97 | 635.06 | 849.33 | 85.36 |

Checklist prompt, same questions and same rows:

| Model | Prompting | Correctness | Faithfulness | Mean latency ms | Mean input tokens | Mean output tokens |
|---|---|---:|---:|---:|---:|---:|
| ALLaM 7B | zero-shot | 0.30 | 0.67 | 2778.91 | 710.91 | 71.33 |
| ALLaM 7B | few-shot | 0.24 | 0.58 | 5644.23 | 1107.91 | 96.67 |
| gpt-oss 120B | zero-shot | 0.73 | 0.97 | 688.83 | 660.06 | 131.39 |
| gpt-oss 120B | few-shot | 0.73 | 0.97 | 880.73 | 977.06 | 133.06 |
| Qwen 27B | zero-shot | 0.88 | 0.97 | 682.7 | 648.85 | 77.82 |
| Qwen 27B | few-shot | 0.88 | 0.97 | 679.49 | 1003.85 | 80.09 |

Context completeness was the weak metric on the first run. The checklist raised it for every model. On that prompt, zero-shot and few-shot match for gpt-oss (0.73) and for Qwen (0.88). Few-shot costs more input tokens. ALLaM's few-shot run is slower and less faithful than its zero-shot run.

Answer correctness on the same saved answers is higher, because an omitted extra column is no longer a miss. Checklist prompt:

| Model | Prompting | Answer correctness | Context completeness | Faithfulness (original) | Faithfulness (associations) |
|---|---|---:|---:|---:|---:|
| ALLaM 7B | zero-shot | 0.91 | 0.30 | 0.67 | 0.64 |
| ALLaM 7B | few-shot | 0.64 | 0.24 | 0.58 | 0.58 |
| gpt-oss 120B | zero-shot | 0.82 | 0.73 | 0.97 | 0.94 |
| gpt-oss 120B | few-shot | 0.82 | 0.73 | 0.97 | 0.94 |
| Qwen 27B | zero-shot | 0.97 | 0.88 | 0.97 | 0.94 |
| Qwen 27B | few-shot | 0.97 | 0.88 | 0.97 | 0.94 |

Qwen is the strongest model on both readings. The baseline split is in `llm/results/metric_comparison.md`. The before-and-after note is `llm/results/before_after.md`.

### What the misses were

The rules classifier, not the model, failed eight items: QA11 (wrong head-to-head metric), QA12, QA13 and QA19 (labelled out of scope), QA24 (race stop instead of the team stop), QA45b (a sprint was not refused), QA36 ("Michael" stayed ambiguous), QA47 (debut instead of first win).

On the baseline prompt the asked number was usually right and the other columns were missing. ALLaM also invents years inside a range. After the checklist, gpt-oss and Qwen include those columns. The remaining misses are long rows: a full podium, every pit stop, or every driver who changed team. Examples are in each `report.md`.

## Official Neo4j evaluation

CSV files stay in `llm/results/baseline/` and `llm/results/improved/`. When `config.txt` is in place:

```
.\.venv\Scripts\python.exe -m llm.evaluate --source neo4j --version baseline --shot both
.\.venv\Scripts\python.exe -m llm.evaluate --source neo4j --version improved --shot both
```

Output goes to `llm/results/neo4j/baseline/` and `llm/results/neo4j/improved/`.

## Files

| file | role |
|---|---|
| `models.py` | the three model ids |
| `prompts.py` | Persona, Context, Task, few-shot examples, checklist prompt |
| `client.py` | reads the key, calls Groq, records latency and tokens |
| `answer.py` | one turn, including clarification, refusal, empty results, and API failure. `answer_all` calls every model |
| `ask.py` | terminal test, CSV or Neo4j |
| `csv_retriever.py` | temporary adapter with the same block keys as Member 2's retriever. `retrieval/` is unchanged |
| `metrics.py` | the scores above |
| `evaluate.py` | runs the test set |
| `rescore_v2.py` | scores saved answers again |
| `report.py` | tables, SVG charts, error notes |

`csv_retriever.py` follows the template rules for year range, classified finishes, half-up rounding, and empty pit data before 2011. Pandas is installed but Windows blocks its DLL, so the joins use the standard-library `csv` module.

```
.\.venv\Scripts\python.exe -m pytest tests/test_llm.py tests/test_csv_retriever.py
```

## For Member 4

Pass the retrieval dict from `retrieval.retriever.Retriever` straight in. This layer does not open the CSV adapter unless you construct `CsvRetriever` yourself.

```python
from llm.answer import answer_all

results = answer_all(question, analysis, check, retrieval, slots, few_shot=True, prompt_version="improved")
```

Each result has `answer`, `model_id`, `prompt`, `prompting`, `latency_ms`, `input_tokens`, `output_tokens`, `source`, and `error`.

`source` is `llm`, `fallback` (the call failed and the rows are in `answer`), `clarification`, `refusal`, `empty`, or `prediction`. For two columns in the chat, call `answer_turn` twice with the same arguments and two ids from `llm.MODEL_IDS`.

Do not commit `.env` or `config.txt`.
