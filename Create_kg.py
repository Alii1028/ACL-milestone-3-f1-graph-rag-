"""
Milestone 2 - Formula 1 Knowledge Graph (Team 16)

Builds the Knowledge Graph in Neo4j from the 9 CSV files in the data/ folder
next to this script, following the schema of the milestone description.

    python Create_kg.py

- Connection details are read from config.txt (URI, USERNAME, PASSWORD and,
  if present, DATABASE). Each value is read by its key, not by its line number.
- Parent nodes (Driver, Constructor, Circuit, Season, Status, Race) are created
  before the fact nodes (Result, Qualifying, PitStop).
- Every node and relationship is written with MERGE on a unique identifier, so
  running the script again does not create duplicates.
- Missing values (the literal \\N and empty cells) are not stored: the property
  is omitted.
"""

import csv
import os
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
BATCH_SIZE = 5000


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def read_config(path):
    """Read KEY=VALUE lines into a dict (keys are matched by name, not by position)."""
    config = {}
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    return config


# --------------------------------------------------------------------------- #
# Value conversion (missing values return None and are then omitted)
# --------------------------------------------------------------------------- #
def is_missing(value):
    return value is None or value.strip() in ("", "\\N")


def to_int(value):
    if is_missing(value):
        return None
    try:
        return int(value)
    except ValueError:
        return int(float(value))


def to_float(value):
    return None if is_missing(value) else float(value)


def to_str(value):
    return None if is_missing(value) else value


def to_date(value):
    return None if is_missing(value) else date.fromisoformat(value.strip())


def read_csv(name):
    with open(os.path.join(DATA_DIR, name), newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def props(row, spec):
    """spec: list of (property name, CSV column, converter). Missing values are left out."""
    out = {}
    for prop, column, convert in spec:
        value = convert(row.get(column))
        if value is not None:
            out[prop] = value
    return out


# --------------------------------------------------------------------------- #
# Schema: property name, CSV column, type
# --------------------------------------------------------------------------- #
DRIVER = [
    ("driverId", "driverId", to_int), ("driverRef", "driverRef", to_str),
    ("number", "number", to_int), ("code", "code", to_str),
    ("forename", "forename", to_str), ("surname", "surname", to_str),
    ("dob", "dob", to_date), ("nationality", "nationality", to_str),
]
CONSTRUCTOR = [
    ("constructorId", "constructorId", to_int), ("constructorRef", "constructorRef", to_str),
    ("constructor_name", "name", to_str), ("constructor_nationality", "nationality", to_str),
]
CIRCUIT = [
    ("circuitId", "circuitId", to_int), ("circuitRef", "circuitRef", to_str),
    ("circuit_name", "name", to_str), ("circuit_loc", "location", to_str),
    ("circuit_country", "country", to_str), ("lat", "lat", to_float),
    ("lng", "lng", to_float), ("alt", "alt", to_int),
]
SEASON = [("year", "year", to_int)]
STATUS = [("statusId", "statusId", to_int), ("status", "status", to_str)]
RACE = [
    ("raceId", "raceId", to_int), ("year", "year", to_int), ("round", "round", to_int),
    ("name", "name", to_str), ("date", "date", to_date), ("time", "time", to_str),
]
RESULT = [
    ("resultId", "resultId", to_int), ("number", "number", to_int), ("grid", "grid", to_int),
    ("position", "position", to_int), ("positionText", "positionText", to_str),
    ("positionOrder", "positionOrder", to_int), ("points", "points", to_float),
    ("laps", "laps", to_int), ("time", "time", to_str), ("milliseconds", "milliseconds", to_int),
    ("fastestLap", "fastestLap", to_int), ("rank", "rank", to_int),
    ("fastestLapTime", "fastestLapTime", to_str), ("fastestLapSpeed", "fastestLapSpeed", to_float),
]
QUALIFYING = [
    ("qualifyId", "qualifyId", to_int), ("number", "number", to_int),
    ("position", "position", to_int), ("q1", "q1", to_str), ("q2", "q2", to_str), ("q3", "q3", to_str),
]
PITSTOP = [
    ("stop", "stop", to_int), ("lap", "lap", to_int), ("time", "time", to_str),
    ("duration", "duration", to_str), ("milliseconds", "milliseconds", to_int),
]

# label -> unique identifier property
UNIQUE_KEYS = {
    "Driver": "driverId", "Constructor": "constructorId", "Circuit": "circuitId",
    "Season": "year", "Status": "statusId", "Race": "raceId",
    "Result": "resultId", "Qualifying": "qualifyId", "PitStop": "eventId",
}


# --------------------------------------------------------------------------- #
# Rows: {"id": unique identifier, "props": node properties, + foreign keys for the links}
# --------------------------------------------------------------------------- #
def entity_rows(file_name, spec, key):
    rows = []
    for row in read_csv(file_name):
        p = props(row, spec)
        rows.append({"id": p[key], "props": p})
    return rows


def race_rows():
    rows = []
    for row in read_csv("races.csv"):
        p = props(row, RACE)
        rows.append({"id": p["raceId"], "props": p,
                     "circuitId": to_int(row["circuitId"]), "year": to_int(row["year"])})
    return rows


def result_rows():
    rows = []
    for row in read_csv("results.csv"):
        p = props(row, RESULT)
        rows.append({"id": p["resultId"], "props": p,
                     "raceId": to_int(row["raceId"]), "driverId": to_int(row["driverId"]),
                     "constructorId": to_int(row["constructorId"]), "statusId": to_int(row["statusId"])})
    return rows


def qualifying_rows():
    rows = []
    for row in read_csv("qualifying.csv"):
        p = props(row, QUALIFYING)
        rows.append({"id": p["qualifyId"], "props": p,
                     "raceId": to_int(row["raceId"]), "driverId": to_int(row["driverId"]),
                     "constructorId": to_int(row["constructorId"])})
    return rows


def pitstop_rows():
    rows = []
    for row in read_csv("pit_stops.csv"):
        race_id, driver_id, stop = to_int(row["raceId"]), to_int(row["driverId"]), to_int(row["stop"])
        p = props(row, PITSTOP)
        p["eventId"] = f"{race_id}:{driver_id}:{stop}"          # raceId:driverId:stop
        rows.append({"id": p["eventId"], "props": p, "raceId": race_id, "driverId": driver_id})
    return rows


# --------------------------------------------------------------------------- #
# Writing to Neo4j
# --------------------------------------------------------------------------- #
def run_batches(session, query, rows):
    for start in range(0, len(rows), BATCH_SIZE):
        session.run(query, rows=rows[start:start + BATCH_SIZE]).consume()


def create_constraints(session):
    """One uniqueness constraint per label: fast MERGE and no duplicate identifiers."""
    for label, key in UNIQUE_KEYS.items():
        name = f"{label.lower()}_{key.lower()}_unique"
        try:        # Neo4j 4.4 and 5
            session.run(f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                        f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE").consume()
        except Exception:
            try:    # older Neo4j 4.x syntax
                session.run(f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                            f"ON (n:{label}) ASSERT n.{key} IS UNIQUE").consume()
            except Exception as error:
                print(f"  constraint on {label}.{key} not created: {error}")


def merge_nodes(session, label, rows):
    key = UNIQUE_KEYS[label]
    # SET n = props replaces all properties, so a re-run leaves exactly the CSV values.
    query = (f"UNWIND $rows AS row "
             f"MERGE (n:{label} {{{key}: row.id}}) "
             f"SET n = row.props")
    run_batches(session, query, rows)
    print(f"  {label}: {len(rows)} nodes")


def merge_links(session, label, rel_type, target_label, foreign_key, rows):
    key, target_key = UNIQUE_KEYS[label], UNIQUE_KEYS[target_label]
    query = (f"UNWIND $rows AS row "
             f"MATCH (a:{label} {{{key}: row.id}}) "
             f"MATCH (b:{target_label} {{{target_key}: row.{foreign_key}}}) "
             f"MERGE (a)-[:{rel_type}]->(b)")
    links = [{"id": r["id"], foreign_key: r[foreign_key]} for r in rows if r[foreign_key] is not None]
    run_batches(session, query, links)
    print(f"  ({label})-[:{rel_type}]->({target_label}): {len(links)} relationships")


def build_graph(session):
    print("Creating constraints...")
    create_constraints(session)

    # 1) Parent (entity) nodes first
    print("Creating entity nodes...")
    merge_nodes(session, "Driver", entity_rows("drivers.csv", DRIVER, "driverId"))
    merge_nodes(session, "Constructor", entity_rows("constructors.csv", CONSTRUCTOR, "constructorId"))
    merge_nodes(session, "Circuit", entity_rows("circuits.csv", CIRCUIT, "circuitId"))
    merge_nodes(session, "Season", entity_rows("seasons.csv", SEASON, "year"))
    merge_nodes(session, "Status", entity_rows("status.csv", STATUS, "statusId"))

    races = race_rows()
    merge_nodes(session, "Race", races)
    merge_links(session, "Race", "AT_CIRCUIT", "Circuit", "circuitId", races)
    merge_links(session, "Race", "IN_SEASON", "Season", "year", races)

    # 2) Fact nodes, each linked to its parents
    print("Creating fact nodes...")
    results = result_rows()
    merge_nodes(session, "Result", results)
    merge_links(session, "Result", "FOR_RACE", "Race", "raceId", results)
    merge_links(session, "Result", "BY_DRIVER", "Driver", "driverId", results)
    merge_links(session, "Result", "FOR_CONSTRUCTOR", "Constructor", "constructorId", results)
    merge_links(session, "Result", "HAS_STATUS", "Status", "statusId", results)

    qualifying = qualifying_rows()
    merge_nodes(session, "Qualifying", qualifying)
    merge_links(session, "Qualifying", "FOR_RACE", "Race", "raceId", qualifying)
    merge_links(session, "Qualifying", "BY_DRIVER", "Driver", "driverId", qualifying)
    merge_links(session, "Qualifying", "FOR_CONSTRUCTOR", "Constructor", "constructorId", qualifying)

    pit_stops = pitstop_rows()
    merge_nodes(session, "PitStop", pit_stops)
    merge_links(session, "PitStop", "FOR_RACE", "Race", "raceId", pit_stops)
    merge_links(session, "PitStop", "BY_DRIVER", "Driver", "driverId", pit_stops)

    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print(f"Done. Graph now has {nodes} nodes and {rels} relationships "
          f"(expected 51113 and 163510).")


def main():
    config = read_config(os.path.join(BASE_DIR, "config.txt"))
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    database = config.get("DATABASE")          # optional: only used if config.txt has it
    try:
        session = driver.session(database=database) if database else driver.session()
        with session:
            build_graph(session)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
