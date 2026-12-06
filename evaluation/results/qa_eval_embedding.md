# QA retrieval evaluation (embedding)

Items: 52 | correct end-to-end up to retrieval: 41/52 (78.8%)

| Category | Items | Correct |
|---|---|---|
| driver_performance | 4 | 4 |
| constructor_performance | 4 | 4 |
| head_to_head | 4 | 2 |
| race_facts | 4 | 2 |
| qualifying_grid | 4 | 3 |
| pit_stops | 4 | 4 |
| season_history | 4 | 3 |
| driver_profile | 4 | 4 |
| ambiguous | 4 | 3 |
| follow_up | 5 | 4 |
| out_of_scope | 6 | 4 |
| empty_result | 3 | 2 |
| podium_prediction | 2 | 2 |

## Failures by stage

- **intent**: 10
- **entity**: 1
- **query**: 0

### intent errors

- QA11 `Compare the points of Max Verstappen and Sergio Pérez in the races they shared in 2022` -> metric shared_races (gold points)
- QA12 `In how many Grands Prix did Fernando Alonso and Kimi Räikkönen both take part?` -> intent out_of_scope (gold head_to_head)
- QA13 `Who took the chequered flag first at the 2008 Brazilian Grand Prix?` -> intent out_of_scope (gold race_facts)
- QA14 `Who stood on the podium at the 2021 Abu Dhabi Grand Prix?` -> metric winner (gold podium)
- QA19 `Who made up the most positions at the 2016 Brazilian Grand Prix?` -> metric pole_sitter (gold grid_gain)
- QA27 `Which drivers switched teams from 2018 to 2019?` -> metric drivers_count (gold team_changes)
- QA40 `How many podiums did Charles Leclerc get in 2022? | How many points did he score in 2019?` -> intent constructor_performance (gold driver_performance)
- QA45b `Who won the sprint race in Baku in 2023?` -> expected a refusal, got race_facts
- QA45c `What was the weather like at the 2021 Belgian Grand Prix?` -> expected a refusal, got race_facts
- QA47 `When did Logan Sargeant win his first Grand Prix?` -> metric debut (gold first_win)

### entity errors

- QA36 `How many wins did Schumacher get? | Michael` -> unexpected clarification: Which Michael do you mean: Michael Schumacher (1991–2012), Michael Andretti (1993), Michael Bartels (1991), Michael Bleekemolen (1977–1978) or Michael May (1961)?

Median preprocessing + retrieval latency per item: 12 ms
