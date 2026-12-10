"""
Parameterised Cypher templates: the retrieval layer of the Graph-RAG assistant.

One template per (intent, metric) from preprocessing/intents.py, plus the pre-race
fact templates used by the podium-prediction explainer.

Rules every template follows (Milestone 3, section 2.b):
  * user text never enters the query: values arrive only as $parameters;
  * Milestone 2 labels, relationship types and directions are used unchanged;
  * columns are named with AS;
  * every query ends with LIMIT or an aggregation, so the LLM context stays small.

Parameters (filled by preprocessing.pipeline.to_params; absent ones are passed as null):
  $driverId, $driverId2, $constructorId, $circuitId, $raceId,
  $year, $start_year, $end_year, $year1, $year2, $before_date ("YYYY-MM-DD").
A missing season/range means the whole career (both bounds null).

Owner: Member 2 - Graph retrieval
"""

from dataclasses import dataclass, field
import re

ALL_PARAMS = ("driverId", "driverId2", "constructorId", "circuitId", "raceId",
              "year", "start_year", "end_year", "year1", "year2",
              "grid", "qualifying", "before_date")

DEFAULT_EMPTY = "The knowledge graph has no data for that question."

GP_POINTS = ("Points are Grand Prix points only (sprint races are not in the knowledge graph) "
             "and are raw sums of points scored, without historical dropped-score rules.")

# ---- reusable fragments (constants only, never user text) -------------------------------
YEARS = ("($start_year IS NULL OR s.year >= $start_year) "
         "AND ($end_year IS NULL OR s.year <= $end_year)")
CIRCUIT_FILTER = "($circuitId IS NULL OR ci.circuitId = $circuitId)"
DRIVER_NAME = "d.forename + ' ' + d.surname"
NON_STARTS = "['Did not qualify', 'Did not prequalify', 'Withdrew']"
CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"
RACE_OR_SEASON = "CASE WHEN $raceId IS NOT NULL THEN ra.raceId = $raceId ELSE ra.year = $year END"
CIRCUIT_LABEL = ("CASE WHEN $circuitId IS NULL THEN 'all circuits' "
                 "ELSE head(collect(DISTINCT ci.circuit_name)) END")


@dataclass(frozen=True)
class Template:
    name: str
    intent: str
    metric: str
    description: str
    cypher: str
    graph_cypher: str = None     # returns paths for the subgraph view (list-type answers only)
    empty_message: str = DEFAULT_EMPTY
    empty_when_zero: str = None  # aggregate-only queries return one row of zeros: test this column
    scope: str = ""              # what the figures cover / exclude, passed to the LLM
    hops: int = 1                # longest relationship chain in the MATCH
    entities: tuple = ()         # entity slots the template uses
    m2_query: int = None         # number of the Milestone 2 verification query it generalises
    params_used: tuple = field(default_factory=tuple)

    @property
    def key(self):
        return (self.intent, self.metric)

    @property
    def is_graph(self):
        return self.graph_cypher is not None


def _t(**kw):
    text = kw["cypher"] + (kw.get("graph_cypher") or "")
    referenced = set(re.findall(r"\$([A-Za-z_]\w*)", text))
    kw["params_used"] = tuple(p for p in ALL_PARAMS if p in referenced)
    return Template(**kw)


# =====================================================================================
# driver_performance: driver required; optional season/range and circuit
# =====================================================================================
_DRIVER_RESULTS = f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {YEARS} AND {CIRCUIT_FILTER}"""

_DRIVER_HEAD = f"""RETURN {DRIVER_NAME} AS Driver, {CIRCUIT_LABEL} AS Circuit,
       min(s.year) AS First_Season, max(s.year) AS Last_Season,
       count(DISTINCT ra) AS Races_Entered"""

DRIVER_PERFORMANCE = [
    _t(name="driver_wins", intent="driver_performance", metric="wins",
       description="Number of Grand Prix wins of a driver, optionally in a season/range and at a circuit.",
       cypher=_DRIVER_RESULTS + "\n" + _DRIVER_HEAD +
       ",\n       count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins",
       scope="A win is an official finishing position of 1 in a Grand Prix.",
       hops=3, entities=("driver", "season_or_range", "circuit")),
    _t(name="driver_points", intent="driver_performance", metric="points",
       description="Total Grand Prix points of a driver, optionally in a season/range and at a circuit.",
       cypher=_DRIVER_RESULTS + "\n" + _DRIVER_HEAD +
       ",\n       sum(r.points) AS Points,\n       count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins",
       scope=GP_POINTS, hops=3, entities=("driver", "season_or_range", "circuit"), m2_query=1),
    _t(name="driver_podiums", intent="driver_performance", metric="podiums",
       description="Number of podium finishes (positions 1-3) of a driver.",
       cypher=_DRIVER_RESULTS + "\n" + _DRIVER_HEAD +
       ",\n       count(DISTINCT CASE WHEN r.position <= 3 THEN ra END) AS Podiums"
       ",\n       count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins",
       scope="A podium is an official finishing position of 1, 2 or 3.",
       hops=3, entities=("driver", "season_or_range", "circuit")),
    _t(name="driver_avg_finish", intent="driver_performance", metric="avg_finish",
       description="Average finishing position (positionOrder) of a driver over his starts.",
       cypher=_DRIVER_RESULTS + f"""
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {NON_STARTS}
RETURN {DRIVER_NAME} AS Driver, {CIRCUIT_LABEL} AS Circuit,
       min(s.year) AS First_Season, max(s.year) AS Last_Season,
       count(DISTINCT ra) AS Starts,
       round(avg(toFloat(r.positionOrder)), 2) AS Avg_Finish,
       min(r.positionOrder) AS Best_Finish,
       count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins""",
       scope=("Average of positionOrder over starts (entries that were not 'Did not qualify', "
              "'Did not prequalify' or 'Withdrew'). positionOrder also ranks retirements, behind the "
              "classified finishers, so retirements count in the average."),
       hops=3, entities=("driver", "season_or_range", "circuit"), m2_query=4),
]

# =====================================================================================
# constructor_performance: constructor required; optional season/range
# =====================================================================================
_TEAM_RESULTS = f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS}"""

_TEAM_HEAD = """RETURN c.constructor_name AS Constructor,
       min(s.year) AS First_Season, max(s.year) AS Last_Season,
       count(DISTINCT ra) AS Races"""

_RENAME_NOTE = ("A renamed team is a different constructor in the graph (for example Renault and Alpine), "
                "so its figures under other names are not included.")

CONSTRUCTOR_PERFORMANCE = [
    _t(name="constructor_points", intent="constructor_performance", metric="points",
       description="Total Grand Prix points scored by all of a team's cars.",
       cypher=_TEAM_RESULTS + "\n" + _TEAM_HEAD + ",\n       sum(r.points) AS Points",
       scope=GP_POINTS + " Sums every car of the team; not the official constructors' standings. " + _RENAME_NOTE,
       hops=3, entities=("constructor", "season_or_range")),
    _t(name="constructor_wins", intent="constructor_performance", metric="wins",
       description="Number of races a team won.",
       cypher=_TEAM_RESULTS + "\n" + _TEAM_HEAD +
       ",\n       count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins",
       scope="A win is a team car finishing in position 1. " + _RENAME_NOTE,
       hops=3, entities=("constructor", "season_or_range")),
    _t(name="constructor_podiums", intent="constructor_performance", metric="podiums",
       description="Number of podium finishes by a team's cars (two cars on the podium count twice).",
       cypher=_TEAM_RESULTS + "\n" + _TEAM_HEAD +
       ",\n       count(CASE WHEN r.position <= 3 THEN r END) AS Podium_Finishes"
       ",\n       count(DISTINCT CASE WHEN r.position <= 3 THEN ra END) AS Races_With_A_Podium",
       scope="Podium_Finishes counts every car in positions 1-3. " + _RENAME_NOTE,
       hops=3, entities=("constructor", "season_or_range")),
    _t(name="constructor_reliability", intent="constructor_performance", metric="reliability",
       description="Share of a team's race entries with a classified finish.",
       cypher=_TEAM_RESULTS + f"""
MATCH (r)-[:HAS_STATUS]->(st:Status)
WITH c, s, ra, r, CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END AS classified
RETURN c.constructor_name AS Constructor,
       min(s.year) AS First_Season, max(s.year) AS Last_Season,
       count(r) AS Entries, sum(classified) AS Classified,
       round(toFloat(sum(classified)) / count(r), 4) AS Reliability""",
       scope=("Reliability = classified entries / all entries, from 0 to 1. Classified means status "
              "'Finished' or '+N Laps'. Retirements for any reason (crashes too) count as not classified. "
              + _RENAME_NOTE),
       hops=3, entities=("constructor", "season_or_range"), m2_query=2),
]

# =====================================================================================
# head_to_head: two drivers; optional constructor (teammates at that team) and season/range
# =====================================================================================
_H2H_RESULTS = f"""
MATCH (d1:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {{driverId: $driverId2}})
MATCH (ra)-[:IN_SEASON]->(s:Season)
MATCH (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE {YEARS}
  AND ($constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId))"""

_H2H_GROUP = """
WITH d1, d2, ra, s, r1, r2, CASE WHEN c1 = c2 THEN c1.constructor_name ELSE 'different teams' END AS Team
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2, Team,
       count(DISTINCT ra) AS Shared_Races, min(s.year) AS First_Season, max(s.year) AS Last_Season,"""

_H2H_SCOPE = ("Only races both drivers entered. Rows are split by team: a team name means they were "
              "teammates there; 'different teams' means they raced for different teams. ")

HEAD_TO_HEAD = [
    _t(name="h2h_finish_ahead", intent="head_to_head", metric="finish_ahead",
       description="How often each of two drivers finished ahead of the other in shared races.",
       cypher=_H2H_RESULTS + _H2H_GROUP + """
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS Driver_2_Ahead
ORDER BY Shared_Races DESC
LIMIT 10""",
       scope=_H2H_SCOPE + "Ahead is decided by positionOrder, which also ranks retirements.",
       hops=4, entities=("driver", "driver2", "constructor", "season_or_range"), m2_query=3),
    _t(name="h2h_quali_ahead", intent="head_to_head", metric="quali_ahead",
       description="How often each of two drivers qualified ahead of the other.",
       cypher=f"""
MATCH (d1:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {{driverId: $driverId2}})
MATCH (ra)-[:IN_SEASON]->(s:Season)
MATCH (q1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), (q2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE {YEARS}
  AND ($constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId))
WITH d1, d2, ra, s, q1, q2, CASE WHEN c1 = c2 THEN c1.constructor_name ELSE 'different teams' END AS Team
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2, Team,
       count(DISTINCT ra) AS Shared_Qualifying_Sessions, min(s.year) AS First_Season, max(s.year) AS Last_Season,
       sum(CASE WHEN q1.position < q2.position THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN q2.position < q1.position THEN 1 ELSE 0 END) AS Driver_2_Ahead
ORDER BY Shared_Qualifying_Sessions DESC
LIMIT 10""",
       scope=_H2H_SCOPE + "Qualifying data covers 1994-2024 only (sparse before 2003).",
       hops=4, entities=("driver", "driver2", "constructor", "season_or_range")),
    _t(name="h2h_points", intent="head_to_head", metric="points",
       description="Points each of two drivers scored in the races they shared.",
       cypher=_H2H_RESULTS + _H2H_GROUP + """
       sum(r1.points) AS Driver_1_Points, sum(r2.points) AS Driver_2_Points
ORDER BY Shared_Races DESC
LIMIT 10""",
       scope=_H2H_SCOPE + GP_POINTS,
       hops=4, entities=("driver", "driver2", "constructor", "season_or_range")),
    _t(name="h2h_shared_races", intent="head_to_head", metric="shared_races",
       description="How many races two drivers shared, and how many as teammates.",
       cypher=_H2H_RESULTS + """
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       count(DISTINCT ra) AS Shared_Races,
       count(DISTINCT CASE WHEN c1 = c2 THEN ra END) AS Races_As_Teammates,
       collect(DISTINCT CASE WHEN c1 = c2 THEN c1.constructor_name END) AS Teams_Together,
       min(s.year) AS First_Season, max(s.year) AS Last_Season""",
       scope="Races both drivers entered.",
       hops=4, entities=("driver", "driver2", "constructor", "season_or_range")),
]

# =====================================================================================
# race_facts: race (winner, podium) or circuit (races held, location)
# =====================================================================================
RACE_FACTS = [
    _t(name="race_winner", intent="race_facts", metric="winner",
       description="Winner of a specific Grand Prix.",
       cypher="""
MATCH (ra:Race {raceId: $raceId})-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (r:Result)-[:FOR_RACE]->(ra)
WHERE r.position = 1
MATCH (r)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN ra.year AS Season, ra.name AS Race, toString(ra.date) AS Date, ci.circuit_name AS Circuit,
       d.forename + ' ' + d.surname AS Winner, c.constructor_name AS Constructor,
       r.grid AS Grid, r.time AS Race_Time, r.points AS Points
LIMIT 3""",
       graph_cypher="""
MATCH p1 = (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {raceId: $raceId})-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.position = 1
MATCH p2 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH p3 = (ra)-[:IN_SEASON]->(s:Season)
RETURN p1, p2, p3
LIMIT 3""",
       empty_message="The knowledge graph has no classified winner for that race.",
       hops=2, entities=("race",)),
    _t(name="race_podium", intent="race_facts", metric="podium",
       description="Top three finishers of a specific Grand Prix.",
       cypher="""
MATCH (ra:Race {raceId: $raceId})-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (r:Result)-[:FOR_RACE]->(ra)
WHERE r.position IN [1, 2, 3]
MATCH (r)-[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN ra.year AS Season, ra.name AS Race, ci.circuit_name AS Circuit,
       r.position AS Position, d.forename + ' ' + d.surname AS Driver, c.constructor_name AS Constructor,
       r.grid AS Grid, r.points AS Points
ORDER BY Position
LIMIT 6""",
       graph_cypher="""
MATCH p1 = (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {raceId: $raceId})-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.position IN [1, 2, 3]
MATCH p2 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN p1, p2
LIMIT 6""",
       hops=2, entities=("race",)),
    _t(name="races_at_circuit", intent="race_facts", metric="races_at_circuit",
       description="How many Grands Prix a circuit hosted, and when.",
       cypher=f"""
MATCH (ci:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS}
RETURN ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       count(ra) AS Races_Held, min(s.year) AS First_Season, max(s.year) AS Last_Season,
       collect(DISTINCT ra.name) AS Race_Names""",
       scope="World Championship races 1950-2024 in the knowledge graph.",
       hops=2, entities=("circuit", "season_or_range")),
    _t(name="circuit_location", intent="race_facts", metric="circuit_location",
       description="Where a circuit is.",
       cypher="""
MATCH (ci:Circuit {circuitId: $circuitId})
RETURN ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       ci.lat AS Latitude, ci.lng AS Longitude, ci.alt AS Altitude_m
LIMIT 1""",
       hops=0, entities=("circuit",)),
]

# =====================================================================================
# qualifying_grid: driver (poles, Q3) or race (grid gains, pole sitter)
# =====================================================================================
QUALIFYING_GRID = [
    _t(name="driver_poles", intent="qualifying_grid", metric="poles",
       description="Pole positions of a driver (qualifying P1), and starts from grid slot 1.",
       cypher=_DRIVER_RESULTS + f"""
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra)
WHERE q.position = 1
RETURN {DRIVER_NAME} AS Driver, {CIRCUIT_LABEL} AS Circuit,
       min(s.year) AS First_Season, max(s.year) AS Last_Season,
       count(DISTINCT ra) AS Races_Entered,
       count(DISTINCT q) AS Pole_Positions,
       count(DISTINCT CASE WHEN r.grid = 1 THEN ra END) AS Started_From_Grid_1""",
       scope=("Pole_Positions counts qualifying P1 and only covers 1994-2024 (qualifying data). "
              "Started_From_Grid_1 uses the race grid and covers every season, after grid penalties."),
       hops=3, entities=("driver", "season_or_range", "circuit")),
    _t(name="driver_q3_appearances", intent="qualifying_grid", metric="q3_appearances",
       description="How often a driver reached Q3 (knockout qualifying, 2006 onward).",
       cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {YEARS} AND {CIRCUIT_FILTER} AND s.year >= 2006
RETURN {DRIVER_NAME} AS Driver, {CIRCUIT_LABEL} AS Circuit,
       min(s.year) AS First_Season, max(s.year) AS Last_Season,
       count(q) AS Qualifying_Sessions, count(q.q3) AS Q3_Appearances,
       round(toFloat(count(q.q3)) / count(q), 3) AS Q3_Rate""",
       scope="Q3 exists from 2006; earlier seasons are excluded. A Q3 appearance is a recorded Q3 session.",
       hops=3, entities=("driver", "season_or_range", "circuit")),
    _t(name="race_grid_gain", intent="qualifying_grid", metric="grid_gain",
       description="Drivers who gained the most places from their grid slot in a race.",
       cypher="""
MATCH (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.position IS NOT NULL AND r.grid > 0
RETURN ra.year AS Season, ra.name AS Race, d.forename + ' ' + d.surname AS Driver,
       c.constructor_name AS Constructor, r.grid AS Grid, r.position AS Finish,
       r.grid - r.position AS Places_Gained
ORDER BY Places_Gained DESC, Finish ASC
LIMIT 5""",
       graph_cypher="""
MATCH p1 = (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.position IS NOT NULL AND r.grid > 0
WITH p1, r ORDER BY r.grid - r.position DESC, r.position ASC LIMIT 5
MATCH p2 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN p1, p2""",
       scope="Classified finishers only; pit-lane starts (grid 0) are excluded.",
       hops=2, entities=("race",)),
    _t(name="race_pole_sitter", intent="qualifying_grid", metric="pole_sitter",
       description="Who took pole (qualifying P1) and who started from grid slot 1 in a race.",
       cypher="""
MATCH (ra:Race {raceId: $raceId})
OPTIONAL MATCH (q:Qualifying)-[:FOR_RACE]->(ra) WHERE q.position = 1
OPTIONAL MATCH (q)-[:BY_DRIVER]->(qd:Driver)
OPTIONAL MATCH (q)-[:FOR_CONSTRUCTOR]->(qc:Constructor)
OPTIONAL MATCH (g:Result)-[:FOR_RACE]->(ra) WHERE g.grid = 1
OPTIONAL MATCH (g)-[:BY_DRIVER]->(gd:Driver)
WITH ra, q, qd, qc, gd
WHERE qd IS NOT NULL OR gd IS NOT NULL
RETURN ra.year AS Season, ra.name AS Race,
       qd.forename + ' ' + qd.surname AS Pole_Sitter, qc.constructor_name AS Constructor,
       coalesce(q.q3, q.q2, q.q1) AS Pole_Lap_Time,
       gd.forename + ' ' + gd.surname AS Started_From_Grid_1
LIMIT 1""",
       graph_cypher="""
MATCH p1 = (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race {raceId: $raceId})
WHERE q.position = 1
MATCH p2 = (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN p1, p2
LIMIT 2""",
       scope="Pole_Sitter comes from qualifying (1994-2024); Started_From_Grid_1 from the race grid (after penalties).",
       hops=1, entities=("race",)),
]

# =====================================================================================
# pit_stops: race or season; optional driver; constructor for team_fastest
# =====================================================================================
_PIT_SCOPE = ("Pit-stop data covers 2011-2024. Durations are the time from pit-lane entry to exit, "
              "not the stationary time, and include red-flag stops.")

_PIT_BASE = f"""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race), (p)-[:BY_DRIVER]->(d:Driver)
WHERE {RACE_OR_SEASON}"""

_PIT_TEAM = """
MATCH (r:Result)-[:FOR_RACE]->(ra), (r)-[:BY_DRIVER]->(d), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)"""

_PIT_ROWS = f"""
RETURN ra.year AS Season, ra.name AS Race, {DRIVER_NAME} AS Driver, c.constructor_name AS Constructor,
       p.stop AS Stop, p.lap AS Lap, p.duration AS Duration_s, p.milliseconds AS Milliseconds"""

PIT_STOPS = [
    _t(name="pit_fastest_stop", intent="pit_stops", metric="fastest_stop",
       description="Fastest pit stops in a race or a season (optionally for one driver).",
       cypher=_PIT_BASE + " AND ($driverId IS NULL OR d.driverId = $driverId)" + _PIT_TEAM + _PIT_ROWS + """
ORDER BY Milliseconds ASC
LIMIT 5""",
       graph_cypher=_PIT_BASE + " AND ($driverId IS NULL OR d.driverId = $driverId)" + """
WITH p, ra, d ORDER BY p.milliseconds ASC LIMIT 5
MATCH g1 = (d)<-[:BY_DRIVER]-(p)-[:FOR_RACE]->(ra)
MATCH g2 = (d)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra)
MATCH g3 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN g1, g2, g3""",
       empty_message="The knowledge graph has no pit-stop data for that race or season (pit stops are recorded from 2011).",
       scope=_PIT_SCOPE, hops=2, entities=("race_or_season", "driver")),
    _t(name="pit_avg_stops", intent="pit_stops", metric="avg_stops",
       description="Average number of pit stops per driver in a race or season.",
       cypher=_PIT_BASE + """ AND ($driverId IS NULL OR d.driverId = $driverId)
WITH ra, d, count(p) AS stops
RETURN count(DISTINCT ra) AS Races, count(*) AS Driver_Race_Entries_With_Stops,
       sum(stops) AS Total_Stops, round(avg(toFloat(stops)), 2) AS Avg_Stops_Per_Driver_Per_Race,
       max(stops) AS Most_Stops_By_One_Driver""",
       empty_when_zero="Races",
       empty_message="The knowledge graph has no pit-stop data for that race or season (pit stops are recorded from 2011).",
       scope=_PIT_SCOPE + " Drivers with no recorded stop in a race are not counted in the average.",
       hops=1, entities=("race_or_season", "driver")),
    _t(name="pit_driver_stops", intent="pit_stops", metric="driver_stops",
       description="Every pit stop of one driver in one race.",
       cypher=_PIT_BASE + " AND d.driverId = $driverId" + _PIT_TEAM + _PIT_ROWS + """
ORDER BY Stop ASC
LIMIT 10""",
       graph_cypher="""
MATCH g1 = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(ra:Race {raceId: $raceId})
RETURN g1 ORDER BY p.stop LIMIT 10""",
       empty_message="The knowledge graph has no pit stop recorded for that driver in that race.",
       scope=_PIT_SCOPE, hops=1, entities=("driver", "race")),
    _t(name="pit_team_fastest", intent="pit_stops", metric="team_fastest",
       description="Fastest pit stops of one team in a race or season.",
       cypher=_PIT_BASE + _PIT_TEAM + """
WHERE c.constructorId = $constructorId""" + _PIT_ROWS + """
ORDER BY Milliseconds ASC
LIMIT 5""",
       graph_cypher=_PIT_BASE + """
MATCH g2 = (d)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra), g3 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructorId})
WITH p, ra, d, g2, g3 ORDER BY p.milliseconds ASC LIMIT 5
MATCH g1 = (d)<-[:BY_DRIVER]-(p)-[:FOR_RACE]->(ra)
RETURN g1, g2, g3""",
       empty_message="The knowledge graph has no pit-stop data for that team in that race or season.",
       scope=_PIT_SCOPE + " The team of a stop is the team of that driver's result in the same race.",
       hops=3, entities=("constructor", "race_or_season")),
]

# =====================================================================================
# season_history: one season (or two seasons for team changes)
# =====================================================================================
SEASON_HISTORY = [
    _t(name="season_points_leader", intent="season_history", metric="points_leader",
       description="Drivers with the most Grand Prix points in a season (top 5).",
       cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WITH s, d, sum(r.points) AS Points, count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins
RETURN s.year AS Season, d.forename + ' ' + d.surname AS Driver, Points, Wins
ORDER BY Points DESC, Wins DESC
LIMIT 5""",
       scope=GP_POINTS + " So the order can differ from the official championship in seasons with "
                         "dropped scores or sprint races.",
       hops=3, entities=("season",), m2_query=1),
    _t(name="season_drivers_count", intent="season_history", metric="drivers_count",
       description="How many drivers (and teams, races) took part in a season.",
       cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN s.year AS Season, count(DISTINCT d) AS Drivers, count(DISTINCT c) AS Constructors,
       count(DISTINCT ra) AS Races""",
       scope="Counts every driver with at least one race entry, including non-qualifiers and Indianapolis 500 entries in the 1950s.",
       hops=3, entities=("season",)),
    _t(name="season_team_changes", intent="season_history", metric="team_changes",
       description="Drivers whose primary team differs between two seasons.",
       cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year IN [$year1, $year2]
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s.year AS yr, c, count(r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, yr, head(collect(c)) AS primary_team
WITH d, collect({yr: yr, team: primary_team}) AS per_year
WITH d, [x IN per_year WHERE x.yr = $year1][0].team AS before, [x IN per_year WHERE x.yr = $year2][0].team AS after
WHERE before IS NOT NULL AND after IS NOT NULL AND before <> after
WITH d, before, after ORDER BY d.surname, d.forename
WITH collect({driver: d.forename + ' ' + d.surname, before: before.constructor_name, after: after.constructor_name}) AS changes
UNWIND changes AS ch
RETURN $year1 AS From_Season, $year2 AS To_Season, size(changes) AS Drivers_Changed,
       ch.driver AS Driver, ch.before AS Team_Before, ch.after AS Team_After
LIMIT 40""",
       empty_message="No driver raced in both seasons for a different primary team, according to the knowledge graph.",
       scope=("A driver's primary team in a season is the team with most of his entries (lower constructorId "
              "on a tie). Only drivers with entries in both seasons are compared; a renamed team counts as a change."),
       hops=3, entities=("two_seasons",), m2_query=5),
    _t(name="season_constructor_leader", intent="season_history", metric="constructor_leader",
       description="Teams with the most Grand Prix points in a season (top 5).",
       cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH s, c, sum(r.points) AS Points, count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins
RETURN s.year AS Season, c.constructor_name AS Constructor, Points, Wins
ORDER BY Points DESC, Wins DESC
LIMIT 5""",
       scope=GP_POINTS + " Sums every car of the team, so it can differ from the official constructors' "
                         "championship (which started in 1958 and used different counting rules in early years).",
       hops=3, entities=("season",)),
]

# =====================================================================================
# driver_profile: one driver
# =====================================================================================
DRIVER_PROFILE = [
    _t(name="driver_nationality", intent="driver_profile", metric="nationality",
       description="A driver's nationality, code and number.",
       cypher="""
MATCH (d:Driver {driverId: $driverId})
RETURN d.forename + ' ' + d.surname AS Driver, d.nationality AS Nationality,
       d.code AS Code, d.number AS Permanent_Number
LIMIT 1""",
       hops=0, entities=("driver",)),
    _t(name="driver_age_dob", intent="driver_profile", metric="age_dob",
       description="A driver's date of birth and age.",
       cypher="""
MATCH (d:Driver {driverId: $driverId})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(ra:Race)
WITH d, min(ra.date) AS first_race, max(ra.date) AS last_race
RETURN d.forename + ' ' + d.surname AS Driver, toString(d.dob) AS Date_Of_Birth,
       duration.between(d.dob, date()).years AS Age_Today,
       duration.between(d.dob, first_race).years AS Age_At_First_Race,
       duration.between(d.dob, last_race).years AS Age_At_Last_Race_In_Data,
       toString(last_race) AS Last_Race_Date
LIMIT 1""",
       scope=("Age_Today is computed from the date of birth and today's date; the knowledge graph does not "
              "record whether a driver is still alive."),
       hops=2, entities=("driver",)),
    _t(name="driver_debut", intent="driver_profile", metric="debut",
       description="A driver's first race entry.",
       cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN d.forename + ' ' + d.surname AS Driver, ra.year AS Season, ra.name AS Race, toString(ra.date) AS Date,
       ci.circuit_name AS Circuit, c.constructor_name AS Constructor, r.grid AS Grid, r.positionText AS Finish
ORDER BY ra.date ASC
LIMIT 1""",
       graph_cypher="""
MATCH p1 = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WITH p1, r ORDER BY ra.date ASC LIMIT 1
MATCH p2 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN p1, p2""",
       scope="The first race entry in the data; it may be a race he did not qualify for (Finish 'F' or 'N').",
       hops=3, entities=("driver",)),
    _t(name="driver_first_win", intent="driver_profile", metric="first_win",
       description="A driver's first Grand Prix win.",
       cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.position = 1
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN d.forename + ' ' + d.surname AS Driver, ra.year AS Season, ra.name AS Race, toString(ra.date) AS Date,
       ci.circuit_name AS Circuit, c.constructor_name AS Constructor, r.grid AS Grid
ORDER BY ra.date ASC
LIMIT 1""",
       graph_cypher="""
MATCH p1 = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.position = 1
WITH p1, r ORDER BY ra.date ASC LIMIT 1
MATCH p2 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN p1, p2""",
       empty_message="The knowledge graph has no Grand Prix win recorded for this driver.",
       hops=3, entities=("driver",)),
]

# =====================================================================================
# Pre-race facts for the podium-prediction explainer (section 4.c).
# All use races strictly before $before_date (the scored race's date).
# =====================================================================================
PREDICTION_FACTS = [
    _t(name="pre_driver_at_circuit", intent="podium_prediction", metric="driver_at_circuit",
       description="The driver's record at this circuit in races before the scored race.",
       cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {{circuitId: $circuitId}})
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($before_date) AND NOT st.status IN {NON_STARTS}
RETURN {DRIVER_NAME} AS Driver, ci.circuit_name AS Circuit,
       count(DISTINCT ra) AS Previous_Starts_Here,
       count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins_Here,
       count(DISTINCT CASE WHEN r.position <= 3 THEN ra END) AS Podiums_Here,
       min(r.positionOrder) AS Best_Finish_Here,
       round(avg(toFloat(r.positionOrder)), 2) AS Avg_Finish_Here,
       toString(max(ra.date)) AS Last_Race_Here""",
       empty_message="The driver had not started a race at this circuit before.",
       hops=2, entities=("driver", "circuit", "before_date")),
    _t(name="pre_constructor_reliability", intent="podium_prediction", metric="constructor_reliability",
       description="The team's reliability over its last 20 entries before the scored race.",
       cypher=f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.date < date($before_date)
MATCH (r)-[:HAS_STATUS]->(st:Status)
WITH c, r, ra, st ORDER BY ra.date DESC LIMIT 20
WITH c, r, ra, CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END AS classified
RETURN c.constructor_name AS Constructor, count(r) AS Entries, sum(classified) AS Classified,
       round(toFloat(sum(classified)) / count(r), 3) AS Reliability,
       toString(min(ra.date)) AS From_Date, toString(max(ra.date)) AS To_Date""",
       empty_message="The team had no race entries before this race.",
       scope="Last 20 entries of the team (both cars) before the scored race; classified = 'Finished' or '+N Laps'.",
       hops=1, entities=("constructor", "before_date")),
    _t(name="pre_driver_recent_results", intent="podium_prediction", metric="driver_recent_results",
       description="The driver's last five results before the scored race.",
       cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.date < date($before_date)
MATCH (r)-[:HAS_STATUS]->(st:Status), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN toString(ra.date) AS Date, ra.name AS Race, c.constructor_name AS Constructor,
       r.grid AS Grid, r.positionText AS Finish, r.points AS Points, st.status AS Status
ORDER BY ra.date DESC
LIMIT 5""",
       empty_message="The driver had no race before this one.",
       hops=1, entities=("driver", "before_date")),
    _t(name="pre_driver_season_so_far", intent="podium_prediction", metric="driver_season_so_far",
       description="The driver's season so far: races, points, wins and podiums before the scored race.",
       cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year})
WHERE ra.date < date($before_date)
RETURN d.forename + ' ' + d.surname AS Driver, s.year AS Season,
       count(DISTINCT ra) AS Races_So_Far, sum(r.points) AS Points_So_Far,
       count(DISTINCT CASE WHEN r.position = 1 THEN ra END) AS Wins_So_Far,
       count(DISTINCT CASE WHEN r.position <= 3 THEN ra END) AS Podiums_So_Far""",
       empty_message="This is the driver's first race of the season.",
       scope=GP_POINTS,
       hops=2, entities=("driver", "season", "before_date")),
]

# The real outcome of the scored race. Shown next to the prediction only; it is post-race
# information, so it is never passed to the explanation prompt.
ACTUAL_RESULT = _t(
    name="actual_result", intent="podium_prediction", metric="actual_result",
    description="The driver's actual finish in the scored race (display only, never in the prompt).",
    cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {raceId: $raceId})
MATCH (r)-[:HAS_STATUS]->(st:Status), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN d.forename + ' ' + d.surname AS Driver, ra.year AS Season, ra.name AS Race,
       c.constructor_name AS Constructor, r.grid AS Grid, r.positionText AS Finish,
       r.positionOrder AS Position_Order, st.status AS Status
ORDER BY r.positionOrder
LIMIT 1""",
    empty_message="The knowledge graph has no result for this driver in this race.",
    hops=1, entities=("driver", "race"))

# ---- registry -------------------------------------------------------------------------
QA_TEMPLATES = (DRIVER_PERFORMANCE + CONSTRUCTOR_PERFORMANCE + HEAD_TO_HEAD + RACE_FACTS
                + QUALIFYING_GRID + PIT_STOPS + SEASON_HISTORY + DRIVER_PROFILE)
TEMPLATES = {t.key: t for t in QA_TEMPLATES}
FACT_TEMPLATES = {t.metric: t for t in PREDICTION_FACTS}
BY_NAME = {t.name: t for t in QA_TEMPLATES + PREDICTION_FACTS + [ACTUAL_RESULT]}


def get_template(intent, metric):
    return TEMPLATES.get((intent, metric))
