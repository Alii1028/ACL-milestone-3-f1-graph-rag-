"""
Entity extraction: drivers, constructors, circuits, races (Grand Prix name + year),
seasons and year ranges, plus grid/qualifying positions for prediction messages.

extract_entities(message, context_years=None) returns the slots this message names,
the ambiguous names that need a clarification question, pronouns that point to the
cached entities, and issues such as a race that does not exist. Required-slot checks
and the clarification wording live in pipeline.check_required().

Rules (agreed in Phase 1-3):
  - exact alias match first (longest phrase wins), then a fuzzy match for words of
    5+ letters with a similarity of at least 90/100;
  - a name shared by several drivers/teams/circuits is narrowed to those active in the
    season or range (from the message, or the cache via context_years); if more than
    one is left, or there is no year, it is returned as ambiguous - never guessed;
  - a first name counts only if exactly one driver with it is left after that narrowing;
  - surnames and first names that are ordinary words (Driver, Hunt, Max, Will...) count
    only when capitalised in the middle of a sentence or written as the full name;
  - year phrases: "before 2020" -> up to 2019, "after 2018" -> from 2019,
    "since/from 2018" -> 2018 to the last season, ranges are inclusive;
  - "this season", "last year"... are not guessed: they are returned as relative_time.

Owner: Member 1 - Intent classification and entity extraction
"""

import re
from functools import lru_cache

from .gazetteer import load_gazetteer, normalize

try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover - fallback keeps the module usable without rapidfuzz
    fuzz = process = None
    import difflib

MAX_PHRASE_WORDS = 6
FUZZY_MIN_LENGTH = 5
FUZZY_MIN_SCORE = 90
MAX_CANDIDATES = 6

# Names that are also ordinary English words: only matched when capitalised mid-sentence.
WORDLIKE = {"bell", "brown", "driver", "green", "hill", "hunt", "love", "may", "miles", "rose",
            "speed", "ward", "us", "bill", "frank", "guy", "jack", "mark", "max", "pat", "paul",
            "ray", "rob", "will", "pacific"}

# Ordinary and domain words that are never fuzzy-matched or read as first names.
STOPWORDS = set("""a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during each few for from
further had has have having he her here hers him his how i if in into is it its itself just me more
most my no nor not now of off on once only or other our out over own same she should so some such
than that the their them then there these they this those through to too under until up very was we
were what when where which while who whom why will with would you your
win wins won winner winning points point podium podiums pole poles race races racing driver drivers
team teams season seasons year years grand prix gp circuit circuits track best most least fastest
fast slowest average total career first last ever many much often times place places finish
finished finishes finishing ahead behind lap laps stop stops pit pitstop pitstops qualifying quali
qualified grid start started starting front row championship champion champions title leader
leading compare comparison versus against gained gain gains lost reliable reliability record
records history born birthday age old young debut nationality country city held hosted predict
prediction chance chances odds formula one constructor constructors standings standing position
positions result results score scored scoring tell show give list name names number count much
between since before after during until across also please thanks thank hello hi""".split())

YEAR = r"(19[5-9]\d|20\d\d)"
RANGE_RULES = [  # (pattern, kind) applied in order on the lower-cased message
    (rf"\bbetween\s+{YEAR}\s+and\s+{YEAR}\b", "span"),
    (rf"\bfrom\s+{YEAR}\s*(?:to|until|till|through|-|–)\s*{YEAR}\b", "span"),
    (rf"\b{YEAR}\s*(?:-|–|to|until|till|through)\s*{YEAR}\b", "span"),
    (rf"\b(?:before|prior to|pre)\s+{YEAR}\b", "before"),
    (rf"\b(?:after|post)\s+{YEAR}\b", "after"),
    (rf"\b(?:since|from)\s+{YEAR}\b", "since"),
    (rf"\b(?:until|till|up to|through)\s+{YEAR}\b", "until"),
]
RELATIVE_TIME = re.compile(r"\b(?:this|current|last|previous|past|next|upcoming|coming)\s+"
                           r"(?:season|year|campaign|championship)\b|\b(?:this|last)\s+year\b")

PRONOUNS = {
    "driver": re.compile(r"\b(?:he|him|his|himself)\b"),
    "constructor": re.compile(r"\b(?:th(?:at|is|e same)\s+(?:team|constructor)|they|them|their)\b"),
    "race": re.compile(r"\bth(?:at|is|e same)\s+(?:race|grand prix|gp)\b"),
    "circuit": re.compile(r"\b(?:th(?:at|is|e same)\s+(?:circuit|track)|there)\b"),
}

POSITION = r"(?:p|position\s*)?(\d{1,2})(?!\d)(?:st|nd|rd|th)?"
GRID_RULES = [
    re.compile(r"\b(?:start(?:s|ing|ed)?\s+(?:from\s+|on\s+)?|from\s+)(?:the\s+)?pole\b"),
    re.compile(rf"\b(?:start(?:s|ing|ed)?|lines?\s+up|grid(?:\s+position)?)\s+(?:from|on|in|at|as)?\s*(?:the\s+grid\s+)?{POSITION}"),
    re.compile(rf"\bfrom\s+p(\d{{1,2}})(?!\d)"),
    re.compile(rf"\bp(\d{{1,2}})(?!\d)\s+on\s+the\s+grid\b"),
]
QUALI_RULES = [
    re.compile(r"\bqualif(?:y|ied|ies|ying)?\s+on\s+pole\b"),
    re.compile(rf"\bquali(?:fied|fies|fying)?\s+(?:in|at|as)?\s*{POSITION}"),
]


# --------------------------------------------------------------------------- #
# Dictionaries (loaded once)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _gaz():
    g = load_gazetteer()
    forenames = {}
    for did, d in g["drivers"].items():
        forenames.setdefault(normalize(d["forename"]), []).append(did)
    g["forename_index"] = forenames
    g["common_words"] = set(g.get("common_words", []))
    g["fuzzy_choices"] = {kind: [a for a in g["index"][kind] if len(a) >= FUZZY_MIN_LENGTH]
                          for kind in ("driver", "constructor", "circuit", "grand_prix")}
    return g


def _span_text(seasons):
    if not seasons:
        return "no races"
    return str(seasons[0]) if seasons[0] == seasons[-1] else f"{seasons[0]}–{seasons[-1]}"


def _candidate(table, item_id):
    item = table[item_id]
    return {"id": item_id, "name": item["name"], "seasons": _span_text(item["seasons"])}


def _active(table, ids, years):
    """Keep IDs that appear in at least one of the given seasons."""
    if not years:
        return ids
    lo, hi = years
    return [i for i in ids if any(lo <= y <= hi for y in table[i]["seasons"])]


def _newest_first(table, ids):
    return sorted(ids, key=lambda i: (table[i]["seasons"][-1] if table[i]["seasons"] else 0), reverse=True)


# --------------------------------------------------------------------------- #
# Years
# --------------------------------------------------------------------------- #
def extract_years(message, first, last):
    """Return season, range, all years named, and years outside the data."""
    text = message.lower()
    rng, consumed = None, []
    for pattern, kind in RANGE_RULES:
        m = re.search(pattern, text)
        if not m:
            continue
        ys = [int(y) for y in m.groups()]
        if kind == "span":
            rng = (min(ys), max(ys))
        elif kind == "before":
            rng = (first, ys[0] - 1)
        elif kind == "after":
            rng = (ys[0] + 1, last)
        elif kind == "since":
            rng = (ys[0], last)
        else:
            rng = (first, ys[0])
        consumed.append(m.span())
        break
    mentioned = [int(m.group(1)) for m in re.finditer(rf"\b{YEAR}\b", text)]
    loose = [int(m.group(1)) for m in re.finditer(rf"\b{YEAR}\b", text)
             if not any(a <= m.start() < b for a, b in consumed)]
    season = None
    if rng is None and len(set(loose)) == 1:
        season = loose[0]
    elif rng is None and len(set(loose)) > 1:
        rng = (min(loose), max(loose))
    outside = sorted({y for y in mentioned if y < first or y > last})
    return season, rng, sorted(set(mentioned)), outside


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #
def _tokens(message):
    """Original tokens with their normalised form and whether they are capitalised mid-sentence."""
    out = []
    for m in re.finditer(r"[^\W_]+", message):
        norm = normalize(m.group())
        if not norm:
            continue
        before = message[:m.start()].rstrip()
        sentence_start = before == "" or before[-1] in ".?!"
        out.append({"text": m.group(), "norm": norm,
                    "capital_mid": m.group()[0].isupper() and not sentence_start,
                    "all_caps": m.group().isupper() and len(m.group()) > 1})
    return out


def _wordlike_blocked(tokens, i, n, phrase):
    """A one-word name that is also an ordinary word needs a capital letter mid-sentence."""
    return n == 1 and phrase in WORDLIKE and not (tokens[i]["capital_mid"] or tokens[i]["all_caps"])


def _fuzzy(word, kind):
    choices = _gaz()["fuzzy_choices"][kind]
    if process is not None:
        hit = process.extractOne(word, choices, scorer=fuzz.ratio, score_cutoff=FUZZY_MIN_SCORE)
        return (hit[0], hit[1]) if hit else None
    best = max(choices, key=lambda c: difflib.SequenceMatcher(None, word, c).ratio(), default=None)
    score = difflib.SequenceMatcher(None, word, best).ratio() * 100 if best else 0
    return (best, score) if score >= FUZZY_MIN_SCORE else None


def _find_names(tokens):
    """Greedy longest-phrase matching over the token list. Returns a list of spans
    {start, end, text, kinds: {kind: alias}, how}."""
    g = _gaz()
    ix = g["index"]
    spans, i = [], 0
    while i < len(tokens):
        found = None
        for n in range(min(MAX_PHRASE_WORDS, len(tokens) - i), 0, -1):
            words = [t["norm"] for t in tokens[i:i + n]]
            phrase, squashed = " ".join(words), "".join(words)
            if _wordlike_blocked(tokens, i, n, phrase):
                continue
            kinds = {}
            for kind in ("driver", "constructor", "circuit", "grand_prix"):
                if phrase in ix[kind]:
                    kinds[kind] = phrase
                elif kind == "constructor" and n > 1 and squashed in ix[kind]:
                    kinds[kind] = squashed
            if kinds:
                found = {"start": i, "end": i + n, "text": " ".join(t["text"] for t in tokens[i:i + n]),
                         "kinds": kinds, "how": "exact"}
                break
        if found:
            spans.append(found)
            i = found["end"]
        else:
            i += 1

    used = {k for s in spans for k in range(s["start"], s["end"])}
    for i, t in enumerate(tokens):
        if i in used or t["norm"].isdigit():
            continue
        # driver codes such as HAM or VER only when written in capitals
        # (checked before stopwords, so NOR is Norris while "nor" stays a word)
        if t["all_caps"] and len(t["text"]) == 3 and t["text"] in g["driver_codes"]:
            spans.append({"start": i, "end": i + 1, "text": t["text"], "kinds": {"driver_code": t["text"]}, "how": "code"})
            continue
        if t["norm"] in STOPWORDS:
            continue
        # first names (decided later against the season context)
        if t["norm"] in g["forename_index"] and (t["norm"] not in WORDLIKE or t["capital_mid"]):
            spans.append({"start": i, "end": i + 1, "text": t["text"], "kinds": {"first_name": t["norm"]}, "how": "first_name"})
            continue
        if len(t["norm"]) >= FUZZY_MIN_LENGTH and t["norm"] not in WORDLIKE and t["norm"] not in g["common_words"]:
            hits = {kind: _fuzzy(t["norm"], kind) for kind in ("driver", "constructor", "circuit", "grand_prix")}
            hits = {k: v for k, v in hits.items() if v and (v[0] not in WORDLIKE or t["capital_mid"])}
            if hits:
                best = max(v[1] for v in hits.values())
                kinds = {k: v[0] for k, v in hits.items() if v[1] == best}
                spans.append({"start": i, "end": i + 1, "text": t["text"], "kinds": kinds,
                              "how": f"fuzzy ({round(best)})"})
    return sorted(spans, key=lambda s: s["start"])


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def extract_entities(message, context_years=None, context_ids=None):
    """context_years: (start, end) from the session cache, used only to narrow
    ambiguous names when the message itself names no season.
    context_ids: {"driver": [ids], "constructor": [ids], "circuit": [ids]} from the cache;
    if exactly one candidate of an ambiguous name is already cached, it is used."""
    context_ids = context_ids or {}
    g = _gaz()
    ix, D, C, CI, R = g["index"], g["drivers"], g["constructors"], g["circuits"], g["races"]
    first, last = g["seasons"]["first"], g["seasons"]["last"]
    low = message.lower()

    season, rng, years, outside = extract_years(message, first, last)
    year_window = (season, season) if season else (rng or (tuple(context_years) if context_years else None))

    out = {"drivers": [], "constructor": None, "circuit": None, "grand_prix": [], "race": None,
           "race_candidates": [], "season": season,
           "range": {"start": rng[0], "end": rng[1]} if rng else None, "years": years,
           "grid": None, "qualifying": None, "pronouns": [], "relative_time": None,
           "out_of_range_years": outside, "ambiguous": {}, "issues": [], "matches": []}

    rel = RELATIVE_TIME.search(low)
    if rel and not years:
        out["relative_time"] = rel.group()

    tokens = _tokens(message)
    for span in _find_names(tokens):
        kinds = span["kinds"]
        if "driver" in kinds and len(kinds) > 1 and span["end"] - span["start"] == 1:
            kinds = _driver_or_other(g, kinds, year_window)
        out["matches"].append({"text": span["text"], "how": span["how"], "as": sorted(kinds)})

        if "driver" in kinds or "driver_code" in kinds or "first_name" in kinds:
            if "driver" in kinds:
                ids = ix["driver"][kinds["driver"]]
            elif "driver_code" in kinds:
                ids = g["driver_codes"][kinds["driver_code"]]
            else:
                ids = g["forename_index"][kinds["first_name"]]
            narrowed = _from_cache(_active(D, ids, year_window) or ids, context_ids.get("driver"), _active(D, ids, year_window))
            if len(narrowed) == 1:
                if all(d["id"] != narrowed[0] for d in out["drivers"]):
                    out["drivers"].append({"id": narrowed[0], "name": D[narrowed[0]]["name"],
                                           "text": span["text"], "how": span["how"]})
            elif "first_name" in kinds and not narrowed:
                continue  # a first name nobody had in that season is ignored
            else:
                pool = _newest_first(D, narrowed or ids)[:MAX_CANDIDATES]
                out["ambiguous"].setdefault("driver", []).append(
                    {"text": span["text"], "candidates": [_candidate(D, i) for i in pool]})

        if "constructor" in kinds:
            ids = ix["constructor"][kinds["constructor"]]
            narrowed = _from_cache(ids, context_ids.get("constructor"), _active(C, ids, year_window))
            if len(narrowed) == 1 or (len(ids) == 1 and year_window and not narrowed):
                cid = narrowed[0] if narrowed else ids[0]
                out["constructor"] = {"id": cid, "name": C[cid]["name"], "text": span["text"], "how": span["how"]}
                if year_window and not narrowed:
                    _lineage_issue(out, g, cid, year_window)
            else:
                pool = _newest_first(C, narrowed or ids)[:MAX_CANDIDATES]
                out["ambiguous"]["constructor"] = [{"text": span["text"], "candidates": [_candidate(C, i) for i in pool]}]

        if "circuit" in kinds:
            ids = ix["circuit"][kinds["circuit"]]
            narrowed = _from_cache(ids, context_ids.get("circuit"), _active(CI, ids, year_window))
            if len(narrowed) == 1 or len(ids) == 1:
                cid = narrowed[0] if narrowed else ids[0]
                out["circuit"] = {"id": cid, "name": CI[cid]["name"], "text": span["text"], "how": span["how"]}
            else:
                pool = _newest_first(CI, narrowed or ids)[:MAX_CANDIDATES]
                out["ambiguous"]["circuit"] = [{"text": span["text"], "candidates": [_candidate(CI, i) for i in pool]}]

        if "grand_prix" in kinds and not out["grand_prix"]:
            out["grand_prix"] = ix["grand_prix"][kinds["grand_prix"]]

    _resolve_race(out, g, season)

    for slot, pattern in PRONOUNS.items():
        if pattern.search(low):
            out["pronouns"].append(slot)

    out["grid"] = _position(low, GRID_RULES)
    out["qualifying"] = _position(low, QUALI_RULES)

    out["named_slots"] = named_slots(out)
    return out


def _driver_or_other(g, kinds, years):
    """A one-word name that is both a surname and a team/circuit/Grand Prix.
    Circuits and Grand Prix names win. Against a team: the one active in the season
    named wins; otherwise the team only if the word is the team's own name
    (Williams, McLaren), else the driver (Hill -> Damon/Graham/Phil Hill)."""
    if "circuit" in kinds or "grand_prix" in kinds:
        return {k: v for k, v in kinds.items() if k != "driver"}
    D, C, ix = g["drivers"], g["constructors"], g["index"]
    word = kinds["constructor"]
    drivers, teams = ix["driver"][kinds["driver"]], ix["constructor"][word]
    if years:
        d_active, t_active = _active(D, drivers, years), _active(C, teams, years)
        if d_active and not t_active:
            return {"driver": kinds["driver"]}
        if t_active and not d_active:
            return {"constructor": word}
    if any(normalize(C[t]["name"]) == word for t in teams):
        return {"constructor": word}
    return {"driver": kinds["driver"]}


def _from_cache(pool, cached, narrowed):
    """If exactly one of the candidates is already in the session cache, keep it;
    otherwise keep the year-narrowed list."""
    if cached and len(pool) > 1:
        hit = [i for i in pool if i in cached]
        if len(hit) == 1:
            return hit
    return narrowed


def _lineage_issue(out, g, cid, years):
    C = g["constructors"]
    group = C[cid]["lineage"]
    if not group:
        return
    siblings = [m for m in g["lineages"][group]["members"] if m != cid and _active(C, [m], years)]
    if siblings:
        out["issues"].append({"slot": "constructor", "type": "lineage",
                              "team": C[cid]["name"], "years": list(years),
                              "suggestions": [_candidate(C, s) for s in siblings]})


def _resolve_race(out, g, season):
    """Grand Prix name + season -> one raceId; circuit + season -> the races held there."""
    R = g["races"]
    if out["grand_prix"] and season:
        hits = _gp_races(g, out["grand_prix"], season)
        if len(hits) == 1:
            rid = hits[0]
            out["race"] = {"id": rid, "name": R[rid]["name"], "year": season}
        elif not hits:
            out["issues"].append({"slot": "race", "type": "no_race", "grand_prix": out["grand_prix"][0], "year": season})
    if out["race"] is None and out["circuit"] and season:
        rids = g["circuit_year"].get(f"{out['circuit']['id']}|{season}", [])
        out["race_candidates"] = [{"id": r, "name": R[r]["name"], "year": season} for r in rids]
        if len(rids) == 1:
            out["race"] = out["race_candidates"][0]


def _gp_races(g, names, season):
    """Races of these Grand Prix names in a season; if none ran under these names,
    try the other names of the same Grand Prix (e.g. Brazilian -> Sao Paulo GP in 2022)."""
    hits = [g["race_lookup"][k] for k in (f"{normalize(n)}|{season}" for n in names) if k in g["race_lookup"]]
    if hits:
        return hits
    others = set()
    for n in names:
        stem = re.sub(r"\s+grand prix$", "", normalize(n))
        others.update(g["index"]["grand_prix"].get(stem, []))
    return [g["race_lookup"][k] for k in (f"{normalize(n)}|{season}" for n in others) if k in g["race_lookup"]]


def _position(text, rules):
    for rule in rules:
        m = rule.search(text)
        if m:
            value = int(m.group(1)) if m.groups() else 1  # "pole" patterns have no number
            if 1 <= value <= 30:
                return value
    return None


def named_slots(entities):
    """Slots this message names - the session cache replaces only these."""
    slots = []
    if entities["drivers"] or entities["ambiguous"].get("driver"):
        slots.append("driver")
    if len(entities["drivers"]) > 1:
        slots.append("driver2")
    if entities["constructor"] or entities["ambiguous"].get("constructor"):
        slots.append("constructor")
    if entities["circuit"] or entities["ambiguous"].get("circuit"):
        slots.append("circuit")
    if entities["race"] or entities["grand_prix"]:
        slots.append("race")
    if entities["season"] is not None:
        slots.append("season")
    if entities["range"]:
        slots.append("range")
    for extra in ("grid", "qualifying"):
        if entities[extra] is not None:
            slots.append(extra)
    return slots
