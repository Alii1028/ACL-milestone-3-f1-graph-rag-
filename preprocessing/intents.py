"""
Intent contract shared by preprocessing, retrieval and the session layer.

Each intent is a family of questions. The `metric` picks one of its question types
(and so the Cypher template). Required slots are checked by
pipeline.check_required() after the session cache has been merged.

Slot names (and the Cypher parameters they become):
    driver -> $driverId, driver2 -> $driverId2, constructor -> $constructorId,
    circuit -> $circuitId, race -> $raceId, season -> $year,
    range -> $start_year / $end_year, two seasons -> $year1 / $year2

Owner: Member 1 - Intent classification and entity extraction
"""

DRIVER_PERFORMANCE = "driver_performance"
CONSTRUCTOR_PERFORMANCE = "constructor_performance"
HEAD_TO_HEAD = "head_to_head"
RACE_FACTS = "race_facts"
QUALIFYING_GRID = "qualifying_grid"
PIT_STOPS = "pit_stops"
SEASON_HISTORY = "season_history"
DRIVER_PROFILE = "driver_profile"
PODIUM_PREDICTION = "podium_prediction"
OUT_OF_SCOPE = "out_of_scope"

# requires: list of alternatives; each alternative is a list of slots that must all be present.
# "season" is satisfied by a single season; "season_or_range" by a season or a year range;
# "two_seasons" by a range/two years (start_year != end_year).
INTENTS = {
    DRIVER_PERFORMANCE: {
        "description": "A driver's results: wins, points, podiums or average finish, for a career, season, range or circuit.",
        "metrics": ["wins", "points", "podiums", "avg_finish"],
        "requires": [["driver"]],
        "optional": ["season_or_range", "circuit"],
    },
    CONSTRUCTOR_PERFORMANCE: {
        "description": "A team's results: points, wins, podiums or reliability, for a season or period.",
        "metrics": ["points", "wins", "podiums", "reliability"],
        "requires": [["constructor"]],
        "optional": ["season_or_range"],
    },
    HEAD_TO_HEAD: {
        "description": "Two drivers compared in shared races: who finished or qualified ahead, points, races together.",
        "metrics": ["finish_ahead", "quali_ahead", "points", "shared_races"],
        "requires": [["driver", "driver2"]],
        "optional": ["constructor", "season_or_range"],
    },
    RACE_FACTS: {
        "description": "Facts about a race or circuit: winner, podium, races held at a circuit, circuit location.",
        "metrics": ["winner", "podium", "races_at_circuit", "circuit_location"],
        "requires": [["race"], ["circuit"]],
        "optional": ["season_or_range"],
        "metric_requires": {"winner": [["race"]], "podium": [["race"]],
                            "races_at_circuit": [["circuit"]], "circuit_location": [["circuit"]]},
    },
    QUALIFYING_GRID: {
        "description": "Qualifying and grid: pole positions, Q3 appearances, places gained from the grid, pole sitter.",
        "metrics": ["poles", "q3_appearances", "grid_gain", "pole_sitter"],
        "requires": [["driver"], ["race"]],
        "optional": ["season_or_range", "circuit"],
        "metric_requires": {"poles": [["driver"]], "q3_appearances": [["driver"]],
                            "grid_gain": [["race"]], "pole_sitter": [["race"]]},
    },
    PIT_STOPS: {
        "description": "Pit stops: fastest stop, average stops, a driver's stops, a team's fastest stop.",
        "metrics": ["fastest_stop", "avg_stops", "driver_stops", "team_fastest"],
        "requires": [["race"], ["season"]],
        "optional": ["driver", "constructor"],
        "metric_requires": {"driver_stops": [["driver", "race"]], "team_fastest": [["constructor", "race"], ["constructor", "season"]]},
    },
    SEASON_HISTORY: {
        "description": "Season-level history: championship points leader, drivers per season, team changes, top constructor.",
        "metrics": ["points_leader", "drivers_count", "team_changes", "constructor_leader"],
        "requires": [["season"]],
        "optional": [],
        "metric_requires": {"team_changes": [["two_seasons"]]},
    },
    DRIVER_PROFILE: {
        "description": "A driver's profile: nationality, date of birth or age, debut race, first win.",
        "metrics": ["nationality", "age_dob", "debut", "first_win"],
        "requires": [["driver"]],
        "optional": [],
    },
    PODIUM_PREDICTION: {
        "description": "Predict whether a driver finishes on the podium in a given race.",
        "metrics": [],
        "requires": [["driver", "race"]],
        "optional": ["grid", "qualifying"],
    },
    OUT_OF_SCOPE: {
        "description": "Questions the knowledge graph cannot answer, or not about Formula 1.",
        "metrics": [],
        "requires": [],
        "optional": [],
    },
}

INTENT_LABELS = list(INTENTS)
