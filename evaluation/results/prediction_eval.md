# Podium prediction explanation cases

| Case | Driver / race | Grid | Probability | Predicted | Actual finish | Fidelity | Causal words |
|---|---|---|---|---|---|---|---|
| PR1 | max_verstappen 2023 Monaco Grand Prix | 1 | 0.736 | podium | 1 | 1.00 | none |
| PR2 | norris 2024 Miami Grand Prix | 5 | 0.228 | podium | 1 | 1.00 | none |
| PR3 | sargeant 2024 Bahrain Grand Prix | 18 | 0.017 | not podium | 20 | 1.00 | none |
| PR4 | gasly 2020 Italian Grand Prix | 10 | 0.016 | not podium | 1 | 1.00 | none |
| PR5 | alonso 2023 Bahrain Grand Prix | 5 | 0.150 | not podium | 3 | 1.00 | none |
| PR6 | leclerc 2022 Monaco Grand Prix | 1 | 0.705 | podium | 4 | 1.00 | none |
| PR7 | piastri 2023 Bahrain Grand Prix | 18 | 0.002 | not podium | R | 1.00 | none |
| PR8 | hamilton 2021 Abu Dhabi Grand Prix | 2 | 0.754 | podium | 2 | 1.00 | none |
| PR9 | manual | 8 | 0.064 | not podium | - | 1.00 | none |
| PR10 | manual entry with an invalid value: must be refused, no probability | - | refused | - | - | - | - |

Chat cases with a known outcome: 5/8 classified correctly (threshold 0.19). Fidelity is the share of the 3 largest local contributions the explanation names.

## PR1 - pole sitter, expected confident podium
- pushed up: Starting grid position (+0.318), Driver's podium rate, last 5 starts (+0.183), Team's average finish, last 5 races (+0.055)
- pushed down: Driver's average finish, last 5 starts (-0.021), Driver's finishing rate, last 10 starts (-0.013), Driver's championship points before the race (official standings, sprints included) (-0.008)
- graph facts used: pre_driver_at_circuit, pre_constructor_reliability, pre_driver_recent_results, pre_driver_season_so_far
- explanation (fallback): The model gives Max Verstappen a 73.6% chance of a podium at the 2023 Monaco Grand Prix, above its 19% threshold, so it predicts a podium. Pushing the estimate up: Starting grid position (1, +31.8 percentage points); Driver's podium rate, last 5 starts (1.00, +18.3 percentage points); Team's average finish, last 5 races (1.8, +5.5 percentage points). Pulling it down: Driver's average finish, last 5 starts (1.4, -2.1 percentage points); Driver's finishing rate, last 10 starts (1.00, -1.3 percentage points); Driver's championship points before the race (official standings, sprints included) (119, -0.8 percentage points). These are the signals the model relies on; they do not decide the race.

## PR2 - P5 start, probability just above the 0.19 threshold
- pushed up: Qualifying gap to pole (+0.034), Starting grid position (+0.031), Driver's podium rate, last 5 starts (+0.024)
- pushed down: Driver's wins this season before the race (-0.011), Driver's finishing rate, last 10 starts (-0.008), Team's mechanical retirement rate, last 10 races (-0.007)
- graph facts used: pre_driver_at_circuit, pre_constructor_reliability, pre_driver_recent_results, pre_driver_season_so_far
- explanation (fallback): The model gives Lando Norris a 22.8% chance of a podium at the 2024 Miami Grand Prix, above its 19% threshold, so it predicts a podium. Pushing the estimate up: Qualifying gap to pole (0.40%, +3.4 percentage points); Starting grid position (5, +3.1 percentage points); Driver's podium rate, last 5 starts (0.40, +2.4 percentage points). Pulling it down: Driver's wins this season before the race (0, -1.1 percentage points); Driver's finishing rate, last 10 starts (0.90, -0.8 percentage points); Team's mechanical retirement rate, last 10 races (0.05, -0.8 percentage points). These are the signals the model relies on; they do not decide the race.

## PR3 - back-of-grid car, expected non-podium
- pushed up: Team already in this season's standings (+0.043), Driver's finishing rate, last 10 starts (+0.011), Team's mechanical retirement rate, last 10 races (+0.005)
- pushed down: Starting grid position (-0.096), Driver's podium rate, last 5 starts (-0.026), Team's average finish, last 5 races (-0.023)
- graph facts used: pre_driver_at_circuit, pre_constructor_reliability, pre_driver_recent_results
- explanation (fallback): The model gives Logan Sargeant a 1.7% chance of a podium at the 2024 Bahrain Grand Prix, below its 19% threshold, so it predicts no podium. Pushing the estimate up: Team already in this season's standings (no, +4.3 percentage points); Driver's finishing rate, last 10 starts (0.60, +1.1 percentage points); Team's mechanical retirement rate, last 10 races (0.00, +0.5 percentage points). Pulling it down: Starting grid position (18, -9.6 percentage points); Driver's podium rate, last 5 starts (0.00, -2.6 percentage points); Team's average finish, last 5 races (13.2, -2.3 percentage points). These are the signals the model relies on; they do not decide the race.

## PR4 - surprise win from P10: a missed podium (false negative)
- pushed up: Driver's finishing rate, last 10 starts (+0.003), Driver's average finish, last 5 starts (+0.002), Grid minus qualifying position (+0.000)
- pushed down: Starting grid position (-0.068), Driver's podium rate, last 5 starts (-0.020), Team's podium rate, last 5 races (-0.015)
- graph facts used: pre_driver_at_circuit, pre_constructor_reliability, pre_driver_recent_results, pre_driver_season_so_far
- explanation (fallback): The model gives Pierre Gasly a 1.6% chance of a podium at the 2020 Italian Grand Prix, below its 19% threshold, so it predicts no podium. Pushing the estimate up: Driver's finishing rate, last 10 starts (0.80, +0.3 percentage points); Driver's average finish, last 5 starts (11, +0.2 percentage points); Grid minus qualifying position (0, +0.0 percentage points). Pulling it down: Starting grid position (10, -6.8 percentage points); Driver's podium rate, last 5 starts (0.00, -2.0 percentage points); Team's podium rate, last 5 races (0.00, -1.5 percentage points). These are the signals the model relies on; they do not decide the race.

## PR5 - P5 start to P3: a near-threshold false negative
- pushed up: Driver already in this season's standings (+0.033), Team already in this season's standings (+0.029), Qualifying gap to pole (+0.022)
- pushed down: Driver's podium rate, last 5 starts (-0.051), Driver's championship points before the race (official standings, sprints included) (-0.012), Team's podium rate, last 5 races (-0.010)
- graph facts used: pre_driver_at_circuit, pre_constructor_reliability, pre_driver_recent_results
- explanation (fallback): The model gives Fernando Alonso a 15.0% chance of a podium at the 2023 Bahrain Grand Prix, below its 19% threshold, so it predicts no podium. Pushing the estimate up: Driver already in this season's standings (no, +3.3 percentage points); Team already in this season's standings (no, +2.9 percentage points); Qualifying gap to pole (0.70%, +2.2 percentage points). Pulling it down: Driver's podium rate, last 5 starts (0.00, -5.1 percentage points); Driver's championship points before the race (official standings, sprints included) (0, -1.2 percentage points); Team's podium rate, last 5 races (0.00, -1.0 percentage points). These are the signals the model relies on; they do not decide the race.

## PR6 - pole but finished 4th: a false positive
- pushed up: Starting grid position (+0.328), Driver's podium rate, last 5 starts (+0.074), Qualifying gap to pole (+0.059)
- pushed down: Driver's average finish, last 5 starts (-0.004), Team's mechanical retirement rate, last 10 races (-0.004), Grid minus qualifying position (-0.002)
- graph facts used: pre_driver_at_circuit, pre_constructor_reliability, pre_driver_recent_results, pre_driver_season_so_far
- explanation (fallback): The model gives Charles Leclerc a 70.5% chance of a podium at the 2022 Monaco Grand Prix, above its 19% threshold, so it predicts a podium. Pushing the estimate up: Starting grid position (1, +32.8 percentage points); Driver's podium rate, last 5 starts (0.60, +7.4 percentage points); Qualifying gap to pole (0.00%, +5.9 percentage points). Pulling it down: Driver's average finish, last 5 starts (6.2, -0.4 percentage points); Team's mechanical retirement rate, last 10 races (0.05, -0.4 percentage points); Grid minus qualifying position (0, -0.2 percentage points). These are the signals the model relies on; they do not decide the race.

## PR7 - rookie debut from P18: no driver history
- pushed up: Driver already in this season's standings (+0.046), Team already in this season's standings (+0.041), Driver's finishing rate, last 10 starts (+0.009)
- pushed down: Starting grid position (-0.119), Qualifying gap to pole (-0.038), Driver's first start (-0.030)
- graph facts used: pre_constructor_reliability
- explanation (fallback): The model gives Oscar Piastri a 0.2% chance of a podium at the 2023 Bahrain Grand Prix, below its 19% threshold, so it predicts no podium. Pushing the estimate up: Driver already in this season's standings (no, +4.6 percentage points); Team already in this season's standings (no, +4.1 percentage points); Driver's finishing rate, last 10 starts (not available, +0.9 percentage points). Pulling it down: Starting grid position (18, -11.9 percentage points); Qualifying gap to pole (2.67%, -3.8 percentage points); Driver's first start (yes, -3.0 percentage points). These are the signals the model relies on; they do not decide the race.

## PR8 - grid given in the chat message
- pushed up: Starting grid position (+0.256), Driver's podium rate, last 5 starts (+0.127), Driver's wins this season before the race (+0.110)
- pushed down: Team's mechanical retirement rate, last 10 races (-0.018), Driver's average finish, last 5 starts (-0.015), Driver's championship points before the race (official standings, sprints included) (-0.009)
- graph facts used: pre_driver_at_circuit, pre_constructor_reliability, pre_driver_recent_results, pre_driver_season_so_far
- explanation (fallback): The model gives Lewis Hamilton a 75.4% chance of a podium at the 2021 Abu Dhabi Grand Prix, above its 19% threshold, so it predicts a podium. Pushing the estimate up: Starting grid position (2, +25.6 percentage points); Driver's podium rate, last 5 starts (1.00, +12.7 percentage points); Driver's wins this season before the race (8, +11.0 percentage points). Pulling it down: Team's mechanical retirement rate, last 10 races (0.00, -1.8 percentage points); Driver's average finish, last 5 starts (1.4, -1.5 percentage points); Driver's championship points before the race (official standings, sprints included) (369.5, -0.9 percentage points). These are the signals the model relies on; they do not decide the race.

## PR9 - manual entry: mid-field driver, P8, average form
- pushed up: Team's average finish, last 5 races (+0.008), Driver's average finish, last 5 starts (+0.004), Driver's championship points before the race (official standings, sprints included) (+0.000)
- pushed down: Starting grid position (-0.055), Driver's wins this season before the race (-0.009), Driver's podium rate, last 5 starts (-0.008)
- graph facts used: none
- explanation (fallback): The model gives This driver a 6.4% chance of a podium at the this race, below its 19% threshold, so it predicts no podium. Pushing the estimate up: Team's average finish, last 5 races (8.5, +0.8 percentage points); Driver's average finish, last 5 starts (7.4, +0.4 percentage points); Driver's championship points before the race (official standings, sprints included) (40, +0.0 percentage points). Pulling it down: Starting grid position (8, -5.5 percentage points); Driver's wins this season before the race (0, -0.9 percentage points); Driver's podium rate, last 5 starts (0.20, -0.8 percentage points). These are the signals the model relies on; they do not decide the race.

## PR10 - manual entry with an invalid value: must be refused, no probability
Refused, no probability returned:
- Starting grid position = 0 is outside the valid range 1 to 24.
- Driver's podium rate, last 5 starts = 1.4 is outside the valid range 0 to 1 share.

