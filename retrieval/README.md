# Graph retrieval layer (Member 2)

The language model never writes Cypher. Every question is answered by one of the
parameterised templates in `templates.py`, run by `retriever.py`.

## How to call it (Members 3 and 4)

```python
from preprocessing.pipeline import analyze, check_required
from retrieval import Retriever, describe

retriever = Retriever.from_config()            # once at start-up (st.cache_resource)
a = analyze(message, context_years, context_ids, previous)
check = check_required(a["intent"], a["metric"], merged_slots, a["entities"])
if check["ok"]:
    result = retriever.retrieve(a["intent"], check["metrics"], check["params"])
```

`Retriever.from_config()` reads `config.txt` at the repo root (copy `config.example.txt`;
keys `URI`, `USERNAME`, `PASSWORD`, optional `DATABASE`). `config.txt` is git-ignored.
Another path can be given with `$NEO4J_CONFIG`.

### `retrieve()` result

| key | meaning |
|---|---|
| `intent` | the intent that was run |
| `blocks` | one block per metric (a `summary` question gives several) |
| `empty` | `True` when no block has rows |
| `refused` | `True` for `out_of_scope`: show `message`, **no retrieval trace** |
| `message` | refusal text, or the no-data text when everything is empty; else `None` |

`podium_prediction` returns no blocks: switch to the prediction view (see `prediction/`).

### Block (JSON-serialisable, log it as is)

| key | meaning |
|---|---|
| `template` | template name, e.g. `race_podium` |
| `intent`, `metric`, `description` | what it answers |
| `cypher` | the exact Cypher that ran (trace: "the Cypher query") |
| `params` | the parameters it used (trace: "and its parameters") |
| `columns`, `rows` | named columns and the result rows (trace: "the raw results") |
| `empty` | no rows |
| `message` | the template's no-data sentence when empty. Show it as the answer; do **not** ask the LLM to fill the gap |
| `scope` | what the figures cover and exclude: put it in the LLM context (task: "state the scope") |
| `is_graph` | `True` for list answers that are nodes and edges |
| `subgraph` | when `is_graph`: `{"nodes": [...], "edges": [...], "statements": [...]}` |
| `graph_cypher` | the Cypher that produced the subgraph |
| `latency_ms` | query time |

`subgraph.nodes`: `id`, `label`, `caption` (readable name), `key` (e.g. `driverId=1`), `properties`.
`subgraph.edges`: `source`, `target` (node ids), `type`, `source_caption`, `target_caption`.
`subgraph.statements`: e.g. `(Result: Result P1 (grid 2))-[:BY_DRIVER]->(Driver: Max Verstappen)`.
These give the drawing, the node table, the edge table and the relationship statements the
interface must show. When `is_graph` is `False` (counts, averages, maxima), show the value only.

### Fallback when the LLM call fails

`describe(result)` (or `describe_block(block)`) reads the rows out as plain text, without an LLM.
Show it in both model columns with "API connection error".

## Templates

All 32 question templates, one per `(intent, metric)` of `preprocessing/intents.py`:

| Intent | Metric | Template | Entities | Hops | Answer | vs Milestone 2 |
|---|---|---|---|---|---|---|
| `driver_performance` | `wins` | `driver_wins` | driver, season_or_range, circuit | 3 | value | new |
| `driver_performance` | `points` | `driver_points` | driver, season_or_range, circuit | 3 | value | M2 Q1 |
| `driver_performance` | `podiums` | `driver_podiums` | driver, season_or_range, circuit | 3 | value | new |
| `driver_performance` | `avg_finish` | `driver_avg_finish` | driver, season_or_range, circuit | 3 | value | M2 Q4 |
| `constructor_performance` | `points` | `constructor_points` | constructor, season_or_range | 3 | value | new |
| `constructor_performance` | `wins` | `constructor_wins` | constructor, season_or_range | 3 | value | new |
| `constructor_performance` | `podiums` | `constructor_podiums` | constructor, season_or_range | 3 | value | new |
| `constructor_performance` | `reliability` | `constructor_reliability` | constructor, season_or_range | 3 | value | M2 Q2 |
| `head_to_head` | `finish_ahead` | `h2h_finish_ahead` | driver, driver2, constructor, season_or_range | 4 | value | M2 Q3 |
| `head_to_head` | `quali_ahead` | `h2h_quali_ahead` | driver, driver2, constructor, season_or_range | 4 | value | new |
| `head_to_head` | `points` | `h2h_points` | driver, driver2, constructor, season_or_range | 4 | value | new |
| `head_to_head` | `shared_races` | `h2h_shared_races` | driver, driver2, constructor, season_or_range | 4 | value | new |
| `race_facts` | `winner` | `race_winner` | race | 2 | graph | new |
| `race_facts` | `podium` | `race_podium` | race | 2 | graph | new |
| `race_facts` | `races_at_circuit` | `races_at_circuit` | circuit, season_or_range | 2 | value | new |
| `race_facts` | `circuit_location` | `circuit_location` | circuit | 0 | value | new |
| `qualifying_grid` | `poles` | `driver_poles` | driver, season_or_range, circuit | 3 | value | new |
| `qualifying_grid` | `q3_appearances` | `driver_q3_appearances` | driver, season_or_range, circuit | 3 | value | new |
| `qualifying_grid` | `grid_gain` | `race_grid_gain` | race | 2 | graph | new |
| `qualifying_grid` | `pole_sitter` | `race_pole_sitter` | race | 1 | graph | new |
| `pit_stops` | `fastest_stop` | `pit_fastest_stop` | race or season, driver | 2 | graph | new |
| `pit_stops` | `avg_stops` | `pit_avg_stops` | race or season, driver | 1 | value | new |
| `pit_stops` | `driver_stops` | `pit_driver_stops` | driver, race | 1 | graph | new |
| `pit_stops` | `team_fastest` | `pit_team_fastest` | constructor, race or season | 3 | graph | new |
| `season_history` | `points_leader` | `season_points_leader` | season | 3 | value | M2 Q1 |
| `season_history` | `drivers_count` | `season_drivers_count` | season | 3 | value | new |
| `season_history` | `team_changes` | `season_team_changes` | two seasons | 3 | value | M2 Q5 |
| `season_history` | `constructor_leader` | `season_constructor_leader` | season | 3 | value | new |
| `driver_profile` | `nationality` | `driver_nationality` | driver | 0 | value | new |
| `driver_profile` | `age_dob` | `driver_age_dob` | driver | 2 | value | new |
| `driver_profile` | `debut` | `driver_debut` | driver | 3 | graph | new |
| `driver_profile` | `first_win` | `driver_first_win` | driver | 3 | graph | new |

Section 2 requirements: 8 retrieval intents + `out_of_scope` + `podium_prediction` = 10;
27 templates cross two or more hops (for example Result → Race → Season, Result → Race → Circuit);
14 take more than one entity; 26 are new compared with the five Milestone 2 queries.

Rules every template follows (checked by `tests/test_retrieval.py`):

- values enter only as `$parameters`; user text is never concatenated into Cypher;
- Milestone 2 labels, relationship types and directions are used unchanged; the templates only read;
- every column is named with `AS`; every query ends with `LIMIT` or an aggregation;
- no season or range named means the whole career (both year parameters are null).

The prediction explainer uses four more templates (`pre_driver_at_circuit`,
`pre_constructor_reliability`, `pre_driver_recent_results`, `pre_driver_season_so_far`), all
restricted to races dated strictly before the scored race with `$before_date`, and
`actual_result`, which the prediction view shows but which never enters the prompt.

## Scope notes the answers must carry

- Points are Grand Prix points only: sprint races are not in the knowledge graph, and totals are raw
  sums without historical dropped-score rules.
- A renamed team is a different constructor (Renault and Alpine are separate).
- Qualifying data covers 1994–2024, Q3 exists from 2006, pit stops cover 2011–2024.
- Pit-stop durations are pit-lane times (entry to exit), not stationary times.

## Tests

```bash
python -m pytest tests/test_retrieval.py -v
```

The live tests reproduce the five Milestone 2 verification answers through the templates
(for example Mercedes 2014–2021 reliability 0.9313; Hamilton ahead of Bottas 75 times in 100 shared
races) and check empty results, refusals and parameter safety.
