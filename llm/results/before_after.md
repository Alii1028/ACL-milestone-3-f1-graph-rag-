# Before and after (preliminary CSV evaluation)

Same 33 questions, same retrieved CSV rows, same three models.
The first run used the baseline prompt. Correctness was the weakest metric:
models quoted the number the question asked for and left out the other numbers in the row.
The second run adds a checklist of those row values to the prompt. Nothing in the checklist is new; it is copied from the rows.

| Model | Prompting | Correctness before | Correctness after | Faithfulness before | Faithfulness after |
|---|---|---:|---:|---:|---:|
| `allam-2-7b` | few-shot | 0.150 | 0.240 | 0.670 | 0.580 |
| `allam-2-7b` | zero-shot | 0.150 | 0.300 | 0.760 | 0.670 |
| `openai/gpt-oss-120b` | few-shot | 0.180 | 0.730 | 0.880 | 0.970 |
| `openai/gpt-oss-120b` | zero-shot | 0.060 | 0.730 | 0.910 | 0.970 |
| `qwen/qwen3.8-27b` | few-shot | 0.450 | 0.880 | 0.970 | 0.970 |
| `qwen/qwen3.8-27b` | zero-shot | 0.300 | 0.880 | 0.970 | 0.970 |

Correctness rose for every model. Faithfulness rose for gpt-oss and stayed at 0.97 for Qwen.
ALLaM's faithfulness fell: when the checklist pushes it to list every value, it also invents numbers that are not in the rows.

## What the misses look like

Baseline answers usually kept the one number the question asked for.
A career-wins row also contains races entered and the first and last season. Those were the values left out.
On the checklist prompt, gpt-oss and Qwen include them.
Example, Fernando Alonso career wins, Qwen zero-shot after the change:
"Fernando Alonso has won 32 races in his career. This figure covers his Grand Prix wins from 2001 to 2024, during which he entered 404 races."

ALLaM still drops 404, and on the 2005-2009 podium question it invents the years 2006, 2007 and 2008, which are not columns in the row.
The remaining gpt-oss and Qwen misses are long rows: a full podium list, a list of pit stops, or every driver who changed teams.
The answer then omits one column, such as a points value or a millisecond time.

These figures are preliminary. The official run writes `llm/results/neo4j/` and leaves these CSV files in place:

`python -m llm.evaluate --source neo4j --version baseline --shot both`

`python -m llm.evaluate --source neo4j --version improved --shot both`
