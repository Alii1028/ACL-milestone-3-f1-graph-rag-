"""
Temporary retrieval from the nine CSVs in data/, used while Neo4j is unavailable.

Each handler follows one Cypher template in retrieval/templates.py: the same
filters, the same aggregates, and the same empty-result rule. The figures are
computed from the rows. Nothing here is a stored answer.

Pandas is the natural tool for this, and it is listed in requirements.txt.
On this machine Windows Application Control blocks pandas' compiled library
(the same policy that blocks SciPy), so the joins and group-bys are written
with the standard-library csv module. The operations are the same ones:
filter, join, group, and aggregate.

The block dict uses the same keys as Retriever.run_template. subgraph is None
because a CSV has no nodes or edges to draw. The Neo4j Retriever is unchanged.

These facts are preliminary. The official evaluation should use Neo4j.

Owner: Member 3 - LLM layer
"""

import csv
import html
import time
from collections import defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from retrieval.retriever import OUT_OF_SCOPE_MESSAGE, PREDICTION_MESSAGE, Retriever
from retrieval.templates import BY_NAME, DEFAULT_EMPTY, FACT_TEMPLATES, get_template

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
NON_STARTS = {"Did not qualify", "Did not prequalify", "Withdrew"}
SOURCE_NOTE = (
    "Preliminary facts computed from data/*.csv because Neo4j is unavailable. "
    "The official run should use retrieval.Retriever on the Milestone 2 graph."
)


def _half_up(value, digits):
    """Neo4j round() is half-away-from-zero. Python round() is not."""
    quant = Decimal("1").scaleb(-digits)
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def _as_int(value):
    if value is None or value == "":
        return None
    return int(value)


def _num(value):
    if value is None or value == "":
        return None
    number = float(value)
    return int(number) if number.is_integer() else number


def _py(value):
    if isinstance(value, float):
        value = round(value, 4)
        if abs(value - round(value)) < 1e-9:
            return int(round(value))
    if isinstance(value, list):
        return [item for item in (_py(v) for v in value) if item is not None]
    return value


def _years_between(start, end):
    if start is None or end is None:
        return None
    years = end.year - start.year
    if (end.month, end.day) < (start.month, start.day):
        years -= 1
    return years


def _parse_date(value):
    if not value:
        return None
    year, month, day = value[:10].split("-")
    return date(int(year), int(month), int(day))


def _classified(status):
    return isinstance(status, str) and (status == "Finished" or status.startswith("+"))


def _read(data_dir, name):
    path = Path(data_dir) / name
    if not path.exists():
        from retrieval.retriever import RetrievalError
        raise RetrievalError(f"CSV not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if value in ("\\N", ""):
                row[key] = None
    return rows


class CsvRetriever:
    """Same retrieve() / run_template() / prerace_facts() calls as the Neo4j retriever."""

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir or DATA_DIR)
        self._load(self.data_dir)

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def ping(self):
        return bool(self.entries)

    def _load(self, data_dir):
        drivers = _read(data_dir, "drivers.csv")
        constructors = _read(data_dir, "constructors.csv")
        circuits = _read(data_dir, "circuits.csv")
        races = _read(data_dir, "races.csv")
        results = _read(data_dir, "results.csv")
        qualifying = _read(data_dir, "qualifying.csv")
        pits = _read(data_dir, "pit_stops.csv")
        status_rows = _read(data_dir, "status.csv")
        self.seasons = _read(data_dir, "seasons.csv")

        self.drivers = {int(row["driverId"]): row for row in drivers}
        self.constructors = {}
        for row in constructors:
            if row["name"]:
                row["name"] = html.unescape(row["name"])
            self.constructors[int(row["constructorId"])] = row
        self.circuits = {int(row["circuitId"]): row for row in circuits}
        self.races = {}
        for row in races:
            row["year"] = int(row["year"])
            row["date_obj"] = _parse_date(row["date"])
            self.races[int(row["raceId"])] = row
        status = {int(row["statusId"]): row["status"] for row in status_rows}

        entries = []
        for row in results:
            race = self.races[int(row["raceId"])]
            driver = self.drivers[int(row["driverId"])]
            team = self.constructors[int(row["constructorId"])]
            circuit = self.circuits[int(race["circuitId"])]
            entries.append({
                "raceId": int(row["raceId"]), "driverId": int(row["driverId"]),
                "constructorId": int(row["constructorId"]), "year": race["year"],
                "race_name": race["name"], "date": race["date"], "date_obj": race["date_obj"],
                "circuitId": int(race["circuitId"]), "circuit_name": circuit["name"],
                "forename": driver["forename"], "surname": driver["surname"],
                "constructor_name": team["name"], "grid": _num(row["grid"]),
                "position": _num(row["position"]), "positionText": row["positionText"],
                "positionOrder": _num(row["positionOrder"]), "points": _num(row["points"]) or 0,
                "time": row["time"], "status": status.get(int(row["statusId"])) if row["statusId"] else None,
            })
        self.entries = entries

        self.qualifying = []
        for row in qualifying:
            race = self.races.get(int(row["raceId"]))
            if race is None:
                continue
            self.qualifying.append({
                "raceId": int(row["raceId"]), "driverId": int(row["driverId"]),
                "constructorId": int(row["constructorId"]), "year": race["year"],
                "circuitId": int(race["circuitId"]), "position": _num(row["position"]),
                "q1": row["q1"], "q2": row["q2"], "q3": row["q3"],
            })

        self.pits = []
        by_result = {(row["raceId"], row["driverId"]): row for row in entries}
        for row in pits:
            result = by_result.get((int(row["raceId"]), int(row["driverId"])))
            if result is None:
                continue
            self.pits.append({
                **{k: result[k] for k in ("year", "race_name", "forename", "surname", "constructorId", "constructor_name")},
                "raceId": int(row["raceId"]), "driverId": int(row["driverId"]),
                "stop": _num(row["stop"]), "lap": _num(row["lap"]),
                "duration": row["duration"], "milliseconds": _num(row["milliseconds"]) or 0,
            })

    def _id(self, params, key):
        return _as_int(params.get(key))

    def _years(self, rows, params):
        start, end = params.get("start_year"), params.get("end_year")
        if start is not None:
            rows = [row for row in rows if row["year"] >= int(start)]
        if end is not None:
            rows = [row for row in rows if row["year"] <= int(end)]
        return rows

    def _circuit(self, rows, params):
        circuit = self._id(params, "circuitId")
        if circuit is None:
            return rows
        return [row for row in rows if row["circuitId"] == circuit]

    def _driver_entries(self, params):
        driver = self._id(params, "driverId")
        if driver is None:
            return []
        rows = [row for row in self.entries if row["driverId"] == driver]
        return self._circuit(self._years(rows, params), params)

    def _team_entries(self, params):
        team = self._id(params, "constructorId")
        if team is None:
            return []
        rows = [row for row in self.entries if row["constructorId"] == team]
        return self._years(rows, params)

    def _name(self, row):
        return f"{row['forename']} {row['surname']}"

    def _wins(self, rows):
        return len({row["raceId"] for row in rows if row["position"] == 1})

    def _circuit_label(self, rows, params):
        if self._id(params, "circuitId") is None:
            return "all circuits"
        return rows[0]["circuit_name"] if rows else "all circuits"

    def _row(self, mapping):
        return {key: _py(value) for key, value in mapping.items()}

    def _span(self, rows):
        years = [row["year"] for row in rows]
        return min(years), max(years)

    def _driver_summary(self, params, extra):
        rows = self._driver_entries(params)
        if not rows:
            return []
        first, last = self._span(rows)
        base = {
            "Driver": self._name(rows[0]), "Circuit": self._circuit_label(rows, params),
            "First_Season": first, "Last_Season": last,
            "Races_Entered": len({row["raceId"] for row in rows}),
        }
        base.update(extra(rows))
        return [self._row(base)]

    def driver_wins(self, params):
        return self._driver_summary(params, lambda rows: {"Wins": self._wins(rows)})

    def driver_points(self, params):
        return self._driver_summary(params, lambda rows: {
            "Points": sum(row["points"] for row in rows), "Wins": self._wins(rows)})

    def driver_podiums(self, params):
        return self._driver_summary(params, lambda rows: {
            "Podiums": len({row["raceId"] for row in rows if row["position"] is not None and row["position"] <= 3}),
            "Wins": self._wins(rows)})

    def driver_avg_finish(self, params):
        rows = [row for row in self._driver_entries(params) if row["status"] not in NON_STARTS]
        if not rows:
            return []
        first, last = self._span(rows)
        return [self._row({
            "Driver": self._name(rows[0]), "Circuit": self._circuit_label(rows, params),
            "First_Season": first, "Last_Season": last,
            "Starts": len({row["raceId"] for row in rows}),
            "Avg_Finish": _half_up(sum(row["positionOrder"] for row in rows) / len(rows), 2),
            "Best_Finish": min(row["positionOrder"] for row in rows),
            "Wins": self._wins(rows),
        })]

    def _team_summary(self, params, extra):
        rows = self._team_entries(params)
        if not rows:
            return []
        first, last = self._span(rows)
        base = {
            "Constructor": rows[0]["constructor_name"], "First_Season": first, "Last_Season": last,
            "Races": len({row["raceId"] for row in rows}),
        }
        base.update(extra(rows))
        return [self._row(base)]

    def constructor_points(self, params):
        return self._team_summary(params, lambda rows: {"Points": sum(row["points"] for row in rows)})

    def constructor_wins(self, params):
        return self._team_summary(params, lambda rows: {"Wins": self._wins(rows)})

    def constructor_podiums(self, params):
        def extra(rows):
            podiums = [row for row in rows if row["position"] is not None and row["position"] <= 3]
            return {"Podium_Finishes": len(podiums), "Races_With_A_Podium": len({row["raceId"] for row in podiums})}
        return self._team_summary(params, extra)

    def constructor_reliability(self, params):
        rows = self._team_entries(params)
        if not rows:
            return []
        classified = sum(1 for row in rows if _classified(row["status"]))
        first, last = self._span(rows)
        return [self._row({
            "Constructor": rows[0]["constructor_name"], "First_Season": first, "Last_Season": last,
            "Entries": len(rows), "Classified": classified,
            "Reliability": _half_up(classified / len(rows), 4),
        })]

    def _pair(self, params, table):
        d1, d2 = self._id(params, "driverId"), self._id(params, "driverId2")
        if d1 is None or d2 is None:
            return []
        left = self._years([row for row in table if row["driverId"] == d1], params)
        right = {}
        for row in table:
            if row["driverId"] == d2:
                right.setdefault(row["raceId"], []).append(row)
        both = []
        for row in left:
            for other in right.get(row["raceId"], []):
                both.append((row, other))
        team = self._id(params, "constructorId")
        if team is not None:
            both = [pair for pair in both if pair[0]["constructorId"] == team and pair[1]["constructorId"] == team]
        return both

    def _h2h_rows(self, params, table, position_key, shared_key):
        both = self._pair(params, table)
        if not both:
            return []
        groups = defaultdict(list)
        for left, right in both:
            label = left["constructor_name"] if left["constructorId"] == right["constructorId"] else "different teams"
            groups[label].append((left, right))
        # Names come from the driver table so a merged frame cannot swap them.
        d1, d2 = self.drivers[self._id(params, "driverId")], self.drivers[self._id(params, "driverId2")]
        name1, name2 = f"{d1['forename']} {d1['surname']}", f"{d2['forename']} {d2['surname']}"
        rows = []
        for label, pairs in groups.items():
            ahead1 = sum(1 for left, right in pairs
                         if left[position_key] is not None and right[position_key] is not None
                         and left[position_key] < right[position_key])
            ahead2 = sum(1 for left, right in pairs
                         if left[position_key] is not None and right[position_key] is not None
                         and right[position_key] < left[position_key])
            years = [left["year"] for left, _ in pairs]
            row = {
                "Driver_1": name1, "Driver_2": name2, "Team": label,
                shared_key: len({left["raceId"] for left, _ in pairs}),
                "First_Season": min(years), "Last_Season": max(years),
                "Driver_1_Ahead": ahead1, "Driver_2_Ahead": ahead2,
            }
            rows.append(self._row(row))
        rows.sort(key=lambda row: -row[shared_key])
        return rows[:10]

    def h2h_finish_ahead(self, params):
        return self._h2h_rows(params, self.entries, "positionOrder", "Shared_Races")

    def h2h_quali_ahead(self, params):
        table = []
        for row in self.qualifying:
            driver = self.drivers[row["driverId"]]
            team = self.constructors[row["constructorId"]]
            table.append({**row, "forename": driver["forename"], "surname": driver["surname"],
                          "constructor_name": team["name"]})
        return self._h2h_rows(params, table, "position", "Shared_Qualifying_Sessions")

    def h2h_points(self, params):
        both = self._pair(params, self.entries)
        if not both:
            return []
        groups = defaultdict(list)
        for left, right in both:
            label = left["constructor_name"] if left["constructorId"] == right["constructorId"] else "different teams"
            groups[label].append((left, right))
        d1, d2 = self.drivers[self._id(params, "driverId")], self.drivers[self._id(params, "driverId2")]
        name1, name2 = f"{d1['forename']} {d1['surname']}", f"{d2['forename']} {d2['surname']}"
        rows = []
        for label, pairs in groups.items():
            years = [left["year"] for left, _ in pairs]
            rows.append(self._row({
                "Driver_1": name1, "Driver_2": name2, "Team": label,
                "Shared_Races": len({left["raceId"] for left, _ in pairs}),
                "First_Season": min(years), "Last_Season": max(years),
                "Driver_1_Points": sum(left["points"] for left, _ in pairs),
                "Driver_2_Points": sum(right["points"] for _, right in pairs),
            }))
        rows.sort(key=lambda row: -row["Shared_Races"])
        return rows[:10]

    def h2h_shared_races(self, params):
        both = self._pair(params, self.entries)
        if not both:
            return []
        d1, d2 = self.drivers[self._id(params, "driverId")], self.drivers[self._id(params, "driverId2")]
        same = [pair for pair in both if pair[0]["constructorId"] == pair[1]["constructorId"]]
        teams = sorted({left["constructor_name"] for left, _ in same})
        years = [left["year"] for left, _ in both]
        return [self._row({
            "Driver_1": f"{d1['forename']} {d1['surname']}",
            "Driver_2": f"{d2['forename']} {d2['surname']}",
            "Shared_Races": len({left["raceId"] for left, _ in both}),
            "Races_As_Teammates": len({left["raceId"] for left, _ in same}),
            "Teams_Together": teams,
            "First_Season": min(years), "Last_Season": max(years),
        })]

    def race_winner(self, params):
        race = self._id(params, "raceId")
        rows = [row for row in self.entries if row["raceId"] == race and row["position"] == 1]
        if not rows:
            return []
        row = rows[0]
        return [self._row({
            "Season": row["year"], "Race": row["race_name"], "Date": row["date"],
            "Circuit": row["circuit_name"], "Winner": self._name(row),
            "Constructor": row["constructor_name"], "Grid": row["grid"],
            "Race_Time": row["time"], "Points": row["points"],
        })]

    def race_podium(self, params):
        race = self._id(params, "raceId")
        rows = [row for row in self.entries if row["raceId"] == race and row["position"] is not None and row["position"] <= 3]
        rows.sort(key=lambda row: row["position"])
        return [self._row({
            "Season": row["year"], "Race": row["race_name"], "Circuit": row["circuit_name"],
            "Position": row["position"], "Driver": self._name(row),
            "Constructor": row["constructor_name"], "Grid": row["grid"], "Points": row["points"],
        }) for row in rows[:6]]

    def races_at_circuit(self, params):
        circuit = self._id(params, "circuitId")
        info = self.circuits.get(circuit)
        if info is None:
            return []
        races = [race for race in self.races.values() if int(race["circuitId"]) == circuit]
        races = self._years(races, params)
        if not races:
            return []
        years = [race["year"] for race in races]
        return [self._row({
            "Circuit": info["name"], "Location": info["location"], "Country": info["country"],
            "Races_Held": len(races), "First_Season": min(years), "Last_Season": max(years),
            "Race_Names": sorted({race["name"] for race in races}),
        })]

    def circuit_location(self, params):
        info = self.circuits.get(self._id(params, "circuitId"))
        if info is None:
            return []
        return [self._row({
            "Circuit": info["name"], "Location": info["location"], "Country": info["country"],
            "Latitude": _num(info["lat"]), "Longitude": _num(info["lng"]), "Altitude_m": _num(info["alt"]),
        })]

    def driver_poles(self, params):
        rows = self._driver_entries(params)
        if not rows:
            return []
        race_ids = {row["raceId"] for row in rows}
        driver = self._id(params, "driverId")
        poles = {row["raceId"] for row in self.qualifying
                 if row["driverId"] == driver and row["position"] == 1 and row["raceId"] in race_ids}
        first, last = self._span(rows)
        return [self._row({
            "Driver": self._name(rows[0]), "Circuit": self._circuit_label(rows, params),
            "First_Season": first, "Last_Season": last,
            "Races_Entered": len(race_ids), "Pole_Positions": len(poles),
            "Started_From_Grid_1": len({row["raceId"] for row in rows if row["grid"] == 1}),
        })]

    def driver_q3_appearances(self, params):
        driver = self._id(params, "driverId")
        if driver is None:
            return []
        rows = [row for row in self.qualifying if row["driverId"] == driver and row["year"] >= 2006]
        rows = self._circuit(self._years(rows, params), params)
        if not rows:
            return []
        person = self.drivers[driver]
        q3 = sum(1 for row in rows if row["q3"])
        circuit = self._id(params, "circuitId")
        label = "all circuits" if circuit is None else self.circuits[circuit]["name"]
        years = [row["year"] for row in rows]
        return [self._row({
            "Driver": f"{person['forename']} {person['surname']}", "Circuit": label,
            "First_Season": min(years), "Last_Season": max(years),
            "Qualifying_Sessions": len(rows), "Q3_Appearances": q3,
            "Q3_Rate": _half_up(q3 / len(rows), 3),
        })]

    def race_grid_gain(self, params):
        race = self._id(params, "raceId")
        rows = [dict(row, Places_Gained=row["grid"] - row["position"]) for row in self.entries
                if row["raceId"] == race and row["position"] is not None and row["grid"] is not None and row["grid"] > 0]
        rows.sort(key=lambda row: (-row["Places_Gained"], row["position"]))
        return [self._row({
            "Season": row["year"], "Race": row["race_name"], "Driver": self._name(row),
            "Constructor": row["constructor_name"], "Grid": row["grid"], "Finish": row["position"],
            "Places_Gained": row["Places_Gained"],
        }) for row in rows[:5]]

    def race_pole_sitter(self, params):
        race_id = self._id(params, "raceId")
        race = self.races.get(race_id)
        if race is None:
            return []
        quali = [row for row in self.qualifying if row["raceId"] == race_id and row["position"] == 1]
        grid = [row for row in self.entries if row["raceId"] == race_id and row["grid"] == 1]
        if not quali and not grid:
            return []
        pole_name = pole_team = pole_time = starter = None
        if quali:
            q = quali[0]
            person = self.drivers[q["driverId"]]
            pole_name = f"{person['forename']} {person['surname']}"
            pole_team = self.constructors[q["constructorId"]]["name"]
            pole_time = q["q3"] or q["q2"] or q["q1"]
        if grid:
            starter = self._name(grid[0])
        return [self._row({
            "Season": race["year"], "Race": race["name"], "Pole_Sitter": pole_name,
            "Constructor": pole_team, "Pole_Lap_Time": pole_time, "Started_From_Grid_1": starter,
        })]

    def _pit_slice(self, params):
        race, year = self._id(params, "raceId"), params.get("year")
        if race is not None:
            rows = [row for row in self.pits if row["raceId"] == race]
        elif year is not None:
            rows = [row for row in self.pits if row["year"] == int(year)]
        else:
            return []
        driver = self._id(params, "driverId")
        if driver is not None:
            rows = [row for row in rows if row["driverId"] == driver]
        return rows

    def _pit_record(self, row):
        return self._row({
            "Season": row["year"], "Race": row["race_name"], "Driver": self._name(row),
            "Constructor": row["constructor_name"], "Stop": row["stop"], "Lap": row["lap"],
            "Duration_s": row["duration"], "Milliseconds": row["milliseconds"],
        })

    def pit_fastest_stop(self, params):
        rows = sorted(self._pit_slice(params), key=lambda row: row["milliseconds"])
        return [self._pit_record(row) for row in rows[:5]]

    def pit_avg_stops(self, params):
        rows = self._pit_slice(params)
        if not rows:
            return [{"Races": 0}]
        counts = defaultdict(int)
        for row in rows:
            counts[(row["raceId"], row["driverId"])] += 1
        values = list(counts.values())
        return [self._row({
            "Races": len({row["raceId"] for row in rows}),
            "Driver_Race_Entries_With_Stops": len(values),
            "Total_Stops": sum(values),
            "Avg_Stops_Per_Driver_Per_Race": _half_up(sum(values) / len(values), 2),
            "Most_Stops_By_One_Driver": max(values),
        })]

    def pit_driver_stops(self, params):
        rows = sorted(self._pit_slice(params), key=lambda row: row["stop"])
        return [self._pit_record(row) for row in rows[:10]]

    def pit_team_fastest(self, params):
        team = self._id(params, "constructorId")
        if team is None:
            return []
        rows = [row for row in self._pit_slice(params) if row["constructorId"] == team]
        rows.sort(key=lambda row: row["milliseconds"])
        return [self._pit_record(row) for row in rows[:5]]

    def _grouped(self, rows, key):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        return groups

    def season_points_leader(self, params):
        year = params.get("year")
        if year is None:
            return []
        rows = [row for row in self.entries if row["year"] == int(year)]
        ranked = []
        for group in self._grouped(rows, "driverId").values():
            ranked.append((sum(row["points"] for row in group), self._wins(group), self._name(group[0])))
        ranked.sort(key=lambda item: (-item[0], -item[1]))
        return [self._row({"Season": int(year), "Driver": name, "Points": points, "Wins": wins})
                for points, wins, name in ranked[:5]]

    def season_drivers_count(self, params):
        year = params.get("year")
        if year is None:
            return []
        rows = [row for row in self.entries if row["year"] == int(year)]
        if not rows:
            return []
        return [self._row({
            "Season": int(year), "Drivers": len({row["driverId"] for row in rows}),
            "Constructors": len({row["constructorId"] for row in rows}),
            "Races": len({row["raceId"] for row in rows}),
        })]

    def season_team_changes(self, params):
        y1, y2 = params.get("year1"), params.get("year2")
        if y1 is None or y2 is None:
            return []
        y1, y2 = int(y1), int(y2)
        rows = [row for row in self.entries if row["year"] in (y1, y2)]
        changes = []
        for group in self._grouped(rows, "driverId").values():
            primary = {}
            for year, season in self._grouped(group, "year").items():
                counts = defaultdict(int)
                for row in season:
                    counts[row["constructorId"]] += 1
                primary[year] = sorted(counts, key=lambda cid: (-counts[cid], cid))[0]
            if y1 in primary and y2 in primary and primary[y1] != primary[y2]:
                changes.append((group[0]["surname"], group[0]["forename"], self._name(group[0]),
                                self.constructors[primary[y1]]["name"], self.constructors[primary[y2]]["name"]))
        changes.sort()
        total = len(changes)
        return [self._row({
            "From_Season": y1, "To_Season": y2, "Drivers_Changed": total,
            "Driver": name, "Team_Before": before, "Team_After": after,
        }) for _, _, name, before, after in changes[:40]]

    def season_constructor_leader(self, params):
        year = params.get("year")
        if year is None:
            return []
        rows = [row for row in self.entries if row["year"] == int(year)]
        ranked = []
        for group in self._grouped(rows, "constructorId").values():
            ranked.append((sum(row["points"] for row in group), self._wins(group), group[0]["constructor_name"]))
        ranked.sort(key=lambda item: (-item[0], -item[1]))
        return [self._row({"Season": int(year), "Constructor": name, "Points": points, "Wins": wins})
                for points, wins, name in ranked[:5]]

    def driver_nationality(self, params):
        person = self.drivers.get(self._id(params, "driverId"))
        if person is None:
            return []
        return [self._row({
            "Driver": f"{person['forename']} {person['surname']}", "Nationality": person["nationality"],
            "Code": person["code"], "Permanent_Number": _num(person["number"]),
        })]

    def driver_age_dob(self, params):
        driver = self._id(params, "driverId")
        person = self.drivers.get(driver)
        if person is None:
            return []
        races = [row for row in self.entries if row["driverId"] == driver and row["date_obj"]]
        first = min((row["date_obj"] for row in races), default=None)
        last = max((row["date_obj"] for row in races), default=None)
        born = _parse_date(person["dob"])
        return [self._row({
            "Driver": f"{person['forename']} {person['surname']}",
            "Date_Of_Birth": person["dob"],
            "Age_Today": _years_between(born, date.today()),
            "Age_At_First_Race": _years_between(born, first),
            "Age_At_Last_Race_In_Data": _years_between(born, last),
            "Last_Race_Date": None if last is None else last.isoformat(),
        })]

    def driver_debut(self, params):
        driver = self._id(params, "driverId")
        rows = [row for row in self.entries if row["driverId"] == driver and row["date_obj"]]
        if not rows:
            return []
        row = min(rows, key=lambda item: item["date_obj"])
        return [self._row({
            "Driver": self._name(row), "Season": row["year"], "Race": row["race_name"],
            "Date": row["date"], "Circuit": row["circuit_name"], "Constructor": row["constructor_name"],
            "Grid": row["grid"], "Finish": row["positionText"],
        })]

    def driver_first_win(self, params):
        driver = self._id(params, "driverId")
        rows = [row for row in self.entries if row["driverId"] == driver and row["position"] == 1 and row["date_obj"]]
        if not rows:
            return []
        row = min(rows, key=lambda item: item["date_obj"])
        return [self._row({
            "Driver": self._name(row), "Season": row["year"], "Race": row["race_name"],
            "Date": row["date"], "Circuit": row["circuit_name"], "Constructor": row["constructor_name"],
            "Grid": row["grid"],
        })]

    def _before(self, params):
        raw = params.get("before_date")
        return _parse_date(raw) if raw else None

    def pre_driver_at_circuit(self, params):
        driver, circuit, before = self._id(params, "driverId"), self._id(params, "circuitId"), self._before(params)
        if driver is None or circuit is None or before is None:
            return []
        rows = [row for row in self.entries
                if row["driverId"] == driver and row["circuitId"] == circuit
                and row["date_obj"] and row["date_obj"] < before and row["status"] not in NON_STARTS]
        if not rows:
            return []
        return [self._row({
            "Driver": self._name(rows[0]), "Circuit": rows[0]["circuit_name"],
            "Previous_Starts_Here": len({row["raceId"] for row in rows}),
            "Wins_Here": self._wins(rows),
            "Podiums_Here": len({row["raceId"] for row in rows if row["position"] is not None and row["position"] <= 3}),
            "Best_Finish_Here": min(row["positionOrder"] for row in rows),
            "Avg_Finish_Here": _half_up(sum(row["positionOrder"] for row in rows) / len(rows), 2),
            "Last_Race_Here": max(row["date_obj"] for row in rows).isoformat(),
        })]

    def pre_constructor_reliability(self, params):
        team, before = self._id(params, "constructorId"), self._before(params)
        if team is None or before is None:
            return []
        rows = [row for row in self.entries if row["constructorId"] == team and row["date_obj"] and row["date_obj"] < before]
        rows.sort(key=lambda row: row["date_obj"], reverse=True)
        rows = rows[:20]
        if not rows:
            return []
        classified = sum(1 for row in rows if _classified(row["status"]))
        return [self._row({
            "Constructor": rows[0]["constructor_name"], "Entries": len(rows), "Classified": classified,
            "Reliability": _half_up(classified / len(rows), 3),
            "From_Date": min(row["date_obj"] for row in rows).isoformat(),
            "To_Date": max(row["date_obj"] for row in rows).isoformat(),
        })]

    def pre_driver_recent_results(self, params):
        driver, before = self._id(params, "driverId"), self._before(params)
        if driver is None or before is None:
            return []
        rows = [row for row in self.entries if row["driverId"] == driver and row["date_obj"] and row["date_obj"] < before]
        rows.sort(key=lambda row: row["date_obj"], reverse=True)
        return [self._row({
            "Date": row["date"], "Race": row["race_name"], "Constructor": row["constructor_name"],
            "Grid": row["grid"], "Finish": row["positionText"], "Points": row["points"], "Status": row["status"],
        }) for row in rows[:5]]

    def pre_driver_season_so_far(self, params):
        driver, before, year = self._id(params, "driverId"), self._before(params), params.get("year")
        if driver is None or before is None or year is None:
            return []
        rows = [row for row in self.entries
                if row["driverId"] == driver and row["year"] == int(year) and row["date_obj"] and row["date_obj"] < before]
        if not rows:
            return []
        return [self._row({
            "Driver": self._name(rows[0]), "Season": int(year),
            "Races_So_Far": len({row["raceId"] for row in rows}),
            "Points_So_Far": sum(row["points"] for row in rows),
            "Wins_So_Far": self._wins(rows),
            "Podiums_So_Far": len({row["raceId"] for row in rows if row["position"] is not None and row["position"] <= 3}),
        })]

    def actual_result(self, params):
        driver, race = self._id(params, "driverId"), self._id(params, "raceId")
        rows = [row for row in self.entries if row["driverId"] == driver and row["raceId"] == race]
        if not rows:
            return []
        row = min(rows, key=lambda item: item["positionOrder"] or 999)
        return [self._row({
            "Driver": self._name(row), "Season": row["year"], "Race": row["race_name"],
            "Constructor": row["constructor_name"], "Grid": row["grid"], "Finish": row["positionText"],
            "Position_Order": row["positionOrder"], "Status": row["status"],
        })]

    def run_template(self, template, params):
        started = time.perf_counter()
        handler = getattr(self, template.name, None)
        rows = handler(params or {}) if handler else []
        empty = not rows
        if not empty and template.empty_when_zero and not rows[0].get(template.empty_when_zero):
            rows, empty = [], True
        full = Retriever.full_params(params)
        return {
            "template": template.name, "intent": template.intent, "metric": template.metric,
            "description": template.description, "cypher": template.cypher.strip(),
            "graph_cypher": template.graph_cypher.strip() if template.graph_cypher else None,
            "params": {key: full[key] for key in template.params_used},
            "columns": list(rows[0]) if rows else [], "rows": rows, "empty": empty,
            "message": (template.empty_message or DEFAULT_EMPTY) if empty else None,
            "scope": template.scope, "is_graph": template.is_graph, "subgraph": None,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    def retrieve(self, intent, metrics, params):
        if intent == "out_of_scope":
            return {"intent": intent, "blocks": [], "empty": True, "refused": True,
                    "message": OUT_OF_SCOPE_MESSAGE, "source": "csv", "preliminary": True}
        if intent == "podium_prediction":
            return {"intent": intent, "blocks": [], "empty": True, "refused": False,
                    "message": PREDICTION_MESSAGE, "source": "csv", "preliminary": True}
        blocks = []
        for metric in metrics or []:
            template = get_template(intent, metric)
            if template is None:
                from retrieval.retriever import RetrievalError
                raise RetrievalError(f"No template for intent={intent!r}, metric={metric!r}")
            blocks.append(self.run_template(template, params))
        empty = all(block["empty"] for block in blocks) if blocks else True
        message = None
        if not blocks:
            message = DEFAULT_EMPTY
        elif empty:
            message = " ".join(dict.fromkeys(block["message"] for block in blocks))
        return {"intent": intent, "blocks": blocks, "empty": empty, "refused": False,
                "message": message, "source": "csv", "preliminary": True, "note": SOURCE_NOTE}

    def prerace_facts(self, params, names=None):
        if not params.get("before_date"):
            raise ValueError("before_date (the scored race's date) is required for pre-race facts")
        chosen = [FACT_TEMPLATES[name] for name in (names or FACT_TEMPLATES)]
        return [self.run_template(template, params) for template in chosen]

    def run_named(self, name, params):
        return self.run_template(BY_NAME[name], params)
