"""
Entity dictionaries (gazetteer) for entity extraction.

Builds, from the Milestone 1 CSVs in data/, every driver, constructor, circuit and
race with the same IDs the knowledge graph uses, plus an alias index that maps a
normalised name to the IDs it can mean. Automatic aliases (official names, refs,
surnames, Grand Prix names) are merged with the hand-made ones in aliases.json.

Build once (re-run only if the CSVs or aliases.json change):
    python -m preprocessing.gazetteer
which writes preprocessing/gazetteer.json. Building also needs `pip install wordfreq`
(for the list of common English words that are never fuzzy-matched); using the
saved file does not. The app and tests load that file with
load_gazetteer(), so this part never needs Neo4j.

Owner: Member 1 - Intent classification and entity extraction
"""

import csv
import html
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ALIASES_PATH = Path(__file__).with_name("aliases.json")
GAZETTEER_PATH = Path(__file__).with_name("gazetteer.json")

GRAND_PRIX = re.compile(r"\s+grand prix$")
COMMON_WORDS_TOP = 30000  # most frequent English words checked
COMMON_WORDS_MIN_LENGTH = 5
TEAM_SUFFIX = re.compile(r"\s+(f1 team|team|f1)$")


# --------------------------------------------------------------------------- #
# Text normalisation (shared with entity extraction)
# --------------------------------------------------------------------------- #
def normalize(text):
    """Lower-case, strip accents and HTML entities, keep letters/digits, single spaces.
    'Sergio Pérez' -> 'sergio perez', 'Spa-Francorchamps' -> 'spa francorchamps'."""
    if text is None:
        return ""
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("&", " and ").replace("_", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compact(text):
    """Normalised text without spaces: 'Red Bull' -> 'redbull'."""
    return normalize(text).replace(" ", "")


# --------------------------------------------------------------------------- #
# Reading the CSVs
# --------------------------------------------------------------------------- #
def _read(data_dir, name):
    with open(Path(data_dir) / name, newline="", encoding="utf-8-sig") as handle:
        return [{k: (None if v in ("\\N", "") else v) for k, v in row.items()}
                for row in csv.DictReader(handle)]


def _seasons(rows, key, race_year):
    """Sorted list of seasons in which each ID appears in results."""
    years = defaultdict(set)
    for row in rows:
        years[int(row[key])].add(race_year[int(row["raceId"])])
    return {k: sorted(v) for k, v in years.items()}


def _add(index, alias, value):
    alias = normalize(alias)
    if alias and value not in index[alias]:
        index[alias].append(value)


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build(data_dir=DATA_DIR, aliases_path=ALIASES_PATH):
    drivers_csv = _read(data_dir, "drivers.csv")
    constructors_csv = _read(data_dir, "constructors.csv")
    circuits_csv = _read(data_dir, "circuits.csv")
    races_csv = _read(data_dir, "races.csv")
    results_csv = _read(data_dir, "results.csv")
    manual = json.loads(Path(aliases_path).read_text(encoding="utf-8"))

    race_year = {int(r["raceId"]): int(r["year"]) for r in races_csv}
    driver_seasons = _seasons(results_csv, "driverId", race_year)
    team_seasons = _seasons(results_csv, "constructorId", race_year)
    circuit_seasons = defaultdict(set)
    for r in races_csv:
        circuit_seasons[int(r["circuitId"])].add(int(r["year"]))

    index = {"driver": defaultdict(list), "constructor": defaultdict(list),
             "circuit": defaultdict(list), "circuit_country": defaultdict(list),
             "grand_prix": defaultdict(list)}
    driver_codes = defaultdict(list)

    # Drivers: full name, surname, driverRef (e.g. "max verstappen"), plus nicknames
    drivers, driver_by_ref = {}, {}
    for d in drivers_csv:
        did = int(d["driverId"])
        full = f"{d['forename']} {d['surname']}"
        drivers[did] = {"name": full, "forename": d["forename"], "surname": d["surname"],
                        "ref": d["driverRef"], "code": d["code"],
                        "number": int(d["number"]) if d["number"] else None,
                        "nationality": d["nationality"], "dob": d["dob"],
                        "seasons": driver_seasons.get(did, [])}
        driver_by_ref[d["driverRef"]] = did
        for alias in (full, d["surname"], d["driverRef"]):
            _add(index["driver"], alias, did)
        if d["code"]:
            driver_codes[d["code"].upper()].append(did)

    # Constructors: official name, name without "F1 Team", constructorRef, compact forms
    constructors, team_by_ref = {}, {}
    for c in constructors_csv:
        cid = int(c["constructorId"])
        name = html.unescape(c["name"])
        constructors[cid] = {"name": name, "ref": c["constructorRef"],
                             "nationality": c["nationality"],
                             "seasons": team_seasons.get(cid, []), "lineage": None}
        team_by_ref[c["constructorRef"]] = cid
        short = TEAM_SUFFIX.sub("", normalize(name))
        for alias in (name, short, c["constructorRef"], compact(name), compact(short)):
            _add(index["constructor"], alias, cid)

    # Circuits: official name, circuitRef, city; country kept in its own index
    circuits, circuit_by_ref = {}, {}
    for c in circuits_csv:
        ccid = int(c["circuitId"])
        circuits[ccid] = {"name": c["name"], "ref": c["circuitRef"], "location": c["location"],
                          "country": c["country"], "seasons": sorted(circuit_seasons.get(ccid, []))}
        circuit_by_ref[c["circuitRef"]] = ccid
        for alias in (c["name"], c["circuitRef"], c["location"]):
            _add(index["circuit"], alias, ccid)
        _add(index["circuit_country"], c["country"], ccid)

    # Races: one raceId per (Grand Prix name, year); several per (circuit, year) in 2020-2021
    races, race_lookup, circuit_year = {}, {}, defaultdict(list)
    for r in races_csv:
        rid, year = int(r["raceId"]), int(r["year"])
        races[rid] = {"name": r["name"], "year": year, "round": int(r["round"]),
                      "date": r["date"], "circuitId": int(r["circuitId"])}
        key = f"{normalize(r['name'])}|{year}"
        if key in race_lookup:
            raise ValueError(f"Two races share the name and year: {r['name']} {year}")
        race_lookup[key] = rid
        circuit_year[f"{r['circuitId']}|{year}"].append(rid)
        gp = normalize(r["name"])
        stem = GRAND_PRIX.sub("", gp)
        for alias in (gp, f"{stem} gp", stem):
            _add(index["grand_prix"], alias, r["name"])

    # Hand-made aliases; every key must exist in the data
    def manual_section(section, lookup, target, value_of=lambda k, v: v):
        for key, aliases in manual.get(section, {}).items():
            if key not in lookup:
                raise KeyError(f"aliases.json [{section}]: unknown key '{key}'")
            for alias in aliases:
                _add(index[target], alias, value_of(key, lookup[key]))

    manual_section("drivers", driver_by_ref, "driver")
    manual_section("constructors", team_by_ref, "constructor")
    manual_section("circuits", circuit_by_ref, "circuit")
    gp_names = {r["name"]: r["name"] for r in races_csv}
    manual_section("grand_prix", gp_names, "grand_prix")

    lineages = {}
    for group, refs in manual.get("lineages", {}).items():
        missing = [ref for ref in refs if ref not in team_by_ref]
        if missing:
            raise KeyError(f"aliases.json [lineages.{group}]: unknown refs {missing}")
        members = [team_by_ref[ref] for ref in refs]
        lineages[group] = {"label": " / ".join(constructors[m]["name"] for m in members),
                           "members": members}
        for m in members:
            constructors[m]["lineage"] = group

    for kind in index:
        index[kind] = {alias: sorted(v) if kind != "grand_prix" else v
                       for alias, v in sorted(index[kind].items())}

    years = sorted(race_year.values())
    return {
        "seasons": {"first": years[0], "last": years[-1]},
        "drivers": drivers, "constructors": constructors, "circuits": circuits, "races": races,
        "lineages": lineages,
        "race_lookup": race_lookup,
        "circuit_year": dict(circuit_year),
        "driver_codes": dict(driver_codes),
        "index": index,
        "common_words": _common_words(index),
    }


def _common_words(index):
    """Frequent English words (5+ letters) that are not names themselves. Typo matching
    skips them, so "water" never becomes Walter or "older" Zolder."""
    from wordfreq import top_n_list
    names = {alias for kind in index.values() for alias in kind}
    return sorted({w for w in top_n_list("en", COMMON_WORDS_TOP)
                   if w.isalpha() and len(w) >= COMMON_WORDS_MIN_LENGTH and w not in names})


def save(gazetteer, path=GAZETTEER_PATH):
    Path(path).write_text(json.dumps(gazetteer, ensure_ascii=False, indent=1), encoding="utf-8")


def load_gazetteer(path=GAZETTEER_PATH):
    """Load the saved dictionaries; JSON object keys come back as strings, so the
    entity tables are re-keyed by integer ID."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for table in ("drivers", "constructors", "circuits", "races"):
        data[table] = {int(k): v for k, v in data[table].items()}
    return data


if __name__ == "__main__":
    g = build()
    save(g)
    print(f"Saved {GAZETTEER_PATH.name}: {len(g['drivers'])} drivers, {len(g['constructors'])} constructors, "
          f"{len(g['circuits'])} circuits, {len(g['races'])} races, seasons "
          f"{g['seasons']['first']}-{g['seasons']['last']}, "
          + ", ".join(f"{len(v)} {k} aliases" for k, v in g["index"].items()))
