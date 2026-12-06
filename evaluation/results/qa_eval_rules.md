# QA retrieval evaluation (rules)

Items: 52 | correct end-to-end up to retrieval: 44/52 (84.6%)

| Category | Items | Correct |
|---|---|---|
| driver_performance | 4 | 4 |
| constructor_performance | 4 | 4 |
| head_to_head | 4 | 2 |
| race_facts | 4 | 3 |
| qualifying_grid | 4 | 3 |
| pit_stops | 4 | 3 |
| season_history | 4 | 4 |
| driver_profile | 4 | 4 |
| ambiguous | 4 | 3 |
| follow_up | 5 | 5 |
| out_of_scope | 6 | 5 |
| empty_result | 3 | 2 |
| podium_prediction | 2 | 2 |

## Failures by stage

- **intent**: 7
- **entity**: 1
- **query**: 0

### intent errors

- QA11 `Compare the points of Max Verstappen and Sergio Pérez in the races they shared in 2022` -> metric shared_races (gold points)
- QA12 `In how many Grands Prix did Fernando Alonso and Kimi Räikkönen both take part?` -> intent out_of_scope (gold head_to_head)
- QA13 `Who took the chequered flag first at the 2008 Brazilian Grand Prix?` -> intent out_of_scope (gold race_facts)
- QA19 `Who made up the most positions at the 2016 Brazilian Grand Prix?` -> intent out_of_scope (gold qualifying_grid)
- QA24 `What was Red Bull's fastest pit stop in 2021?` -> metric fastest_stop (gold team_fastest)
- QA45b `Who won the sprint race in Baku in 2023?` -> expected a refusal, got race_facts
- QA47 `When did Logan Sargeant win his first Grand Prix?` -> metric debut (gold first_win)

### entity errors

- QA36 `How many wins did Schumacher get? | Michael` -> unexpected clarification: Which Michael do you mean: Michael Schumacher (1991–2012), Michael Andretti (1993), Michael Bartels (1991), Michael Bleekemolen (1977–1978) or Michael May (1961)?

Median preprocessing + retrieval latency per item: 0 ms
