# Split metrics (preliminary CSV evaluation)

The original files `summary.json` and `calls.jsonl` are unchanged.
Context completeness is the original correctness: every number and name in the row.
Answer correctness only requires the columns that answer the question.
Faithfulness (associations) still rejects extra numbers and extra surnames, and also rejects a number tied to the wrong person or the wrong metric.

## Baseline prompt

| Model | Prompting | Answer correctness | Context completeness | Faithfulness (original) | Faithfulness (associations) |
|---|---|---:|---:|---:|---:|
| `allam-2-7b` | few-shot | 0.7 | 0.15 | 0.67 | 0.67 |
| `allam-2-7b` | zero-shot | 0.79 | 0.15 | 0.76 | 0.76 |
| `openai/gpt-oss-120b` | few-shot | 0.64 | 0.18 | 0.88 | 0.85 |
| `openai/gpt-oss-120b` | zero-shot | 0.55 | 0.06 | 0.91 | 0.91 |
| `qwen/qwen3.8-27b` | few-shot | 0.91 | 0.45 | 0.97 | 0.97 |
| `qwen/qwen3.8-27b` | zero-shot | 0.88 | 0.3 | 0.97 | 0.97 |

## Checklist prompt

| Model | Prompting | Answer correctness | Context completeness | Faithfulness (original) | Faithfulness (associations) |
|---|---|---:|---:|---:|---:|
| `allam-2-7b` | few-shot | 0.64 | 0.24 | 0.58 | 0.58 |
| `allam-2-7b` | zero-shot | 0.91 | 0.3 | 0.67 | 0.64 |
| `openai/gpt-oss-120b` | few-shot | 0.82 | 0.73 | 0.97 | 0.94 |
| `openai/gpt-oss-120b` | zero-shot | 0.82 | 0.73 | 0.97 | 0.94 |
| `qwen/qwen3.8-27b` | few-shot | 0.97 | 0.88 | 0.97 | 0.94 |
| `qwen/qwen3.8-27b` | zero-shot | 0.97 | 0.88 | 0.97 | 0.94 |

These figures use the answers already saved from the CSV runs.
They are not the official Neo4j evaluation.
