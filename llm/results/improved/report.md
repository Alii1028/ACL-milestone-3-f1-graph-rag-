# preliminary CSV evaluation

Source: `csv`. Prompt version: `improved`. Classifier: rules.
These CSV numbers are preliminary. The official facts are the Neo4j template rows.

Pipeline items correct through retrieval: 0.85
Out-of-scope refusal rate: 0.8

| Model | Prompting | Items | Correctness | Faithfulness | Mean latency ms | Mean input tokens | Mean output tokens | API errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `allam-2-7b` | few-shot | 33 | 0.240 | 0.580 | 5644.23 | 1107.91 | 96.67 | 0 |
| `allam-2-7b` | zero-shot | 33 | 0.300 | 0.670 | 2778.91 | 710.91 | 71.33 | 0 |
| `openai/gpt-oss-120b` | few-shot | 33 | 0.730 | 0.970 | 880.73 | 977.06 | 133.06 | 0 |
| `openai/gpt-oss-120b` | zero-shot | 33 | 0.730 | 0.970 | 688.83 | 660.06 | 131.39 | 0 |
| `qwen/qwen3.8-27b` | few-shot | 33 | 0.880 | 0.970 | 679.49 | 1003.85 | 80.09 | 0 |
| `qwen/qwen3.8-27b` | zero-shot | 33 | 0.880 | 0.970 | 682.7 | 648.85 | 77.82 | 0 |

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

### LLM misses (81)
- QA01 [allam-2-7b zero-shot] missed a fact: recall 0.8
- QA01 [allam-2-7b few-shot] missed a fact: recall 0.4
- QA02 [allam-2-7b zero-shot] missed a fact: recall 0.667
- QA02 [allam-2-7b few-shot] missed a fact: recall 0.667
- QA03 [allam-2-7b zero-shot] missed a fact and added a fact: recall 0.667; numbers [2006.0, 2007.0, 2008.0]
- QA03 [allam-2-7b few-shot] missed a fact and added a fact: recall 0.5; numbers [2006.0, 2007.0, 2008.0]
- QA04 [openai/gpt-oss-120b zero-shot] missed a fact: recall 0.875
- QA04 [allam-2-7b zero-shot] missed a fact and added a fact: recall 0.875; numbers [6.0, 2020.0, 2021.0, 2022.0, 2023.0]
- QA04 [allam-2-7b few-shot] missed a fact and added a fact: recall 0.625; numbers [5.0, 6.0, 10.0, 2020.0, 2021.0, 2022.0]
- QA05 [allam-2-7b zero-shot] missed a fact: recall 0.8
- QA05 [allam-2-7b few-shot] missed a fact: recall 0.8
- QA06 [allam-2-7b zero-shot] missed a fact and added a fact: recall 0.8; numbers [2011.0, 2012.0]
