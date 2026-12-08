# preliminary CSV evaluation

Source: `csv`. Prompt version: `baseline`. Classifier: rules.
These CSV numbers are preliminary. The official facts are the Neo4j template rows.

Pipeline items correct through retrieval: 0.85
Out-of-scope refusal rate: 0.8

| Model | Prompting | Items | Correctness | Faithfulness | Mean latency ms | Mean input tokens | Mean output tokens | API errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `allam-2-7b` | few-shot | 33 | 0.150 | 0.670 | 3929.07 | 942.42 | 92.39 | 0 |
| `allam-2-7b` | zero-shot | 33 | 0.150 | 0.760 | 1037.12 | 545.42 | 79.18 | 0 |
| `openai/gpt-oss-120b` | few-shot | 33 | 0.180 | 0.880 | 588.69 | 832.91 | 86.0 | 0 |
| `openai/gpt-oss-120b` | zero-shot | 33 | 0.060 | 0.910 | 597.94 | 515.91 | 87.82 | 0 |
| `qwen/qwen3.8-27b` | few-shot | 33 | 0.450 | 0.970 | 635.06 | 849.33 | 85.36 | 0 |
| `qwen/qwen3.8-27b` | zero-shot | 33 | 0.300 | 0.970 | 844.16 | 494.33 | 64.18 | 0 |

## Error analysis

### intent (7)
- QA11 `Compare the points of Max Verstappen and Sergio Pérez in the races they shared in 2022`: metric shared_races (gold points)
- QA12 `In how many Grands Prix did Fernando Alonso and Kimi Räikkönen both take part?`: intent out_of_scope (gold head_to_head)
- QA13 `Who took the chequered flag first at the 2008 Brazilian Grand Prix?`: intent out_of_scope (gold race_facts)
- QA19 `Who made up the most positions at the 2016 Brazilian Grand Prix?`: intent out_of_scope (gold qualifying_grid)
- QA24 `What was Red Bull's fastest pit stop in 2021?`: metric fastest_stop (gold team_fastest)
- QA45b `Who won the sprint race in Baku in 2023?`: expected a refusal, got race_facts

### entity (1)
- QA36 `Michael`: unexpected clarification: Which Michael do you mean: Michael Schumacher (1991–2012), Michael Andretti (1993), Michael Bartels (1991), Michael Bleekemolen (1977–1978) or Michael May (1961)?

### LLM misses (157)
- QA01 [openai/gpt-oss-120b zero-shot] missed a fact: recall 0.8
- QA01 [qwen/qwen3.8-27b zero-shot] missed a fact: recall 0.8
- QA01 [allam-2-7b zero-shot] missed a fact: recall 0.4
- QA01 [openai/gpt-oss-120b few-shot] missed a fact: recall 0.6
- QA01 [allam-2-7b few-shot] missed a fact: recall 0.8
- QA02 [openai/gpt-oss-120b zero-shot] missed a fact: recall 0.5
- QA02 [qwen/qwen3.8-27b zero-shot] missed a fact: recall 0.667
- QA02 [allam-2-7b zero-shot] missed a fact: recall 0.667
- QA02 [openai/gpt-oss-120b few-shot] missed a fact: recall 0.667
- QA02 [qwen/qwen3.8-27b few-shot] missed a fact: recall 0.667
- QA02 [allam-2-7b few-shot] missed a fact: recall 0.833
- QA03 [openai/gpt-oss-120b zero-shot] missed a fact: recall 0.5
