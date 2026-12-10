"""
Scores for the LLM comparison. A preprocessing or retrieval failure is not
counted as an LLM mistake.

Two correctness scores are kept on purpose:

- context_completeness (the original `correctness`): every name and number in
  the retrieved rows appears in the answer. The saved CSV results use this.
- answer_correctness: the names and values that answer the question. Leaving
  out a different column from the same row does not fail this score.

faithfulness is the original check (no extra number, no extra surname).
faithfulness_associations adds wrong links, such as giving one driver's number
to another driver, or calling a win count a points total.

Out-of-scope refusal: a confident out-of-scope decision, with no model call.

Owner: Member 3 - LLM layer
"""

import re

NUM = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")
NAME_COLUMNS = {"Driver", "Driver_1", "Driver_2", "Winner", "Constructor", "Team",
                "Team_Before", "Team_After", "Nationality", "Pole_Sitter",
                "Started_From_Grid_1", "Circuit"}
SKIP_NUMBERS = {"Latitude", "Longitude", "Altitude_m"}


def _numbers(text):
    found = set()
    for token in NUM.findall(str(text)):
        try:
            found.add(round(float(token.replace(",", "")), 2))
        except ValueError:
            pass
    return found


def _blob(*parts):
    return "\n".join(str(part) for part in parts if part is not None).casefold()


def required_facts(rows):
    names, numbers = [], []
    for row in rows or []:
        for key, value in row.items():
            if isinstance(value, list) or value is None:
                continue
            if key in NAME_COLUMNS and isinstance(value, str) and value != "all circuits":
                names.append(value)
            elif isinstance(value, (int, float)) and key not in SKIP_NUMBERS:
                numbers.append(value)
    return names, numbers


def correctness(answer, rows):
    """Original score: 1 only when every name and number in the rows is present.

    This is context completeness. It is unchanged so the saved CSV results
    stay comparable. An omitted races-entered count fails this score even
    when the asked win count is right.
    """
    names, numbers = required_facts(rows)
    text = str(answer).casefold()
    number_set = _numbers(answer)
    name_hits = sum(1 for name in names if name.casefold() in text)
    number_hits = sum(1 for number in numbers if round(float(number), 2) in number_set)
    total = len(names) + len(numbers)
    if total == 0:
        return None, None
    recall = (name_hits + number_hits) / total
    return recall == 1, recall


# The original function, under the name used in the written comparison.
context_completeness = correctness

# Columns that answer the question. Other columns in the same row are context.
# A leader or "the fastest" question is answered by the first row only.
ANSWER_FIELDS = {
    "wins": ["Wins"],
    "points": ["Points", "Driver_1_Points", "Driver_2_Points"],
    "podiums": ["Podiums", "Podium_Finishes"],
    "avg_finish": ["Avg_Finish"],
    "reliability": ["Reliability"],
    "finish_ahead": ["Driver_1", "Driver_2", "Driver_1_Ahead", "Driver_2_Ahead"],
    "quali_ahead": ["Driver_1", "Driver_2", "Driver_1_Ahead", "Driver_2_Ahead"],
    "shared_races": ["Driver_1", "Driver_2", "Shared_Races"],
    "winner": ["Winner"],
    "podium": ["Driver", "Position"],
    "races_at_circuit": ["Races_Held"],
    "circuit_location": ["Country"],
    "poles": ["Pole_Positions"],
    "q3_appearances": ["Q3_Appearances"],
    "grid_gain": ["Driver", "Places_Gained"],
    "pole_sitter": ["Pole_Sitter"],
    "fastest_stop": ["Driver", "Milliseconds"],
    "avg_stops": ["Avg_Stops_Per_Driver_Per_Race"],
    "driver_stops": ["Stop", "Lap", "Milliseconds"],
    "team_fastest": ["Driver", "Milliseconds"],
    "points_leader": ["Driver", "Points"],
    "drivers_count": ["Drivers"],
    "team_changes": ["Driver", "Team_Before", "Team_After"],
    "constructor_leader": ["Constructor", "Points"],
    "nationality": ["Nationality"],
    "age_dob": ["Date_Of_Birth"],
    "debut": ["Race", "Season"],
    "first_win": ["Race", "Season"],
}
FIRST_ROW_METRICS = {"fastest_stop", "team_fastest", "grid_gain", "points_leader", "constructor_leader"}
SUBJECT_FIELDS = {"Driver", "Driver_1", "Driver_2", "Constructor", "Winner", "Pole_Sitter", "Circuit"}

# Words next to a number, and the columns that word is allowed to describe.
METRIC_WORDS = (
    ("wins", {"Wins"}),
    ("win", {"Wins"}),
    ("won", {"Wins"}),
    ("points", {"Points", "Driver_1_Points", "Driver_2_Points"}),
    ("point", {"Points", "Driver_1_Points", "Driver_2_Points"}),
    ("podiums", {"Podiums", "Podium_Finishes"}),
    ("podium", {"Podiums", "Podium_Finishes"}),
    ("reliability", {"Reliability"}),
    ("poles", {"Pole_Positions"}),
    ("pole positions", {"Pole_Positions"}),
    ("milliseconds", {"Milliseconds"}),
)


def _present(value, answer, number_set):
    if isinstance(value, str):
        return value.casefold() in str(answer).casefold()
    if isinstance(value, (int, float)):
        return round(float(value), 2) in number_set
    return False


def answer_correctness(answer, rows, metric):
    """1 when the asked names and values are in the answer. Also the recall.

    A column that the question did not ask for, such as races entered on a
    wins question, is ignored here.
    """
    fields = ANSWER_FIELDS.get(metric) or []
    chosen = list(rows or [])
    if metric in FIRST_ROW_METRICS and chosen:
        chosen = chosen[:1]
    expected = []
    for row in chosen:
        for key, value in row.items():
            if value is None or isinstance(value, (list, dict)) or value == "all circuits":
                continue
            answers_question = key in fields
            identifies_subject = key in SUBJECT_FIELDS and key != "Circuit" and key not in fields
            if answers_question or identifies_subject:
                expected.append(value)
    number_set = _numbers(answer)
    if not expected:
        return None, None
    hits = sum(1 for value in expected if _present(value, answer, number_set))
    recall = hits / len(expected)
    return recall == 1, recall


def faithfulness(answer, question, rows, scope_text, surnames):
    """True when the answer introduces no extra number and no extra surname."""
    allowed_numbers = set()
    for row in rows or []:
        for value in row.values():
            allowed_numbers |= _numbers(value)
    allowed_numbers |= _numbers(question) | _numbers(scope_text)
    extra_numbers = sorted(_numbers(answer) - allowed_numbers)
    context = _blob(question, scope_text, rows)
    extra_names = []
    folded = str(answer).casefold()
    for surname in surnames:
        if len(surname) < 4:
            continue
        if surname.casefold() not in context and re.search(
            rf"(?<!\w){re.escape(surname.casefold())}(?!\w)", folded
        ):
            # Paddy Driver's surname is also the ordinary word "driver".
            # Count it only when the answer capitalises it as a name.
            if surname.casefold() == "driver" and not re.search(r"(?<!\w)Driver(?!\w)", str(answer)):
                continue
            extra_names.append(surname)
    ok = not extra_numbers and not extra_names
    detail = []
    if extra_numbers:
        detail.append(f"numbers {extra_numbers}")
    if extra_names:
        detail.append(f"names {extra_names[:8]}")
    return ok, "; ".join(detail)


def _owners(rows):
    """Each row's names, and which columns hold each number."""
    owners = []
    for row in rows or []:
        names = []
        for key, value in row.items():
            if key in NAME_COLUMNS and isinstance(value, str) and value != "all circuits":
                names.append(value)
                surname = value.split()[-1]
                if len(surname) >= 4 and surname.casefold() != value.casefold():
                    names.append(surname)
        numbers = {}
        for key, value in row.items():
            if key in SKIP_NUMBERS:
                continue
            for number in _numbers(value):
                numbers.setdefault(number, set()).add(key)
        owners.append({"names": names, "numbers": numbers})
    return owners


SEASON_COLUMNS = {"First_Season", "Last_Season", "Season", "From_Season", "To_Season"}


def _window(answer, start, end, before_n, after_n):
    before = str(answer)[:start].split()[-before_n:]
    after = str(answer)[end:].split()[:after_n]
    return " ".join(before + after)


def faithfulness_associations(answer, question, rows, scope_text, surnames):
    """Original faithfulness, plus a wrong name or a wrong metric next to a number.

    "Bottas won 11" fails when 11 is Hamilton's win count.
    "scored 404 points" fails when 404 is races entered, not points.
    """
    base_ok, base_detail = faithfulness(answer, question, rows, scope_text, surnames)
    problems = []
    if not base_ok and base_detail:
        problems.append(base_detail)
    owners = _owners(rows)
    for match in NUM.finditer(str(answer)):
        number = round(float(match.group().replace(",", "")), 2)
        if not any(number in owner["numbers"] for owner in owners):
            continue
        names_near = _window(str(answer), match.start(), match.end(), 4, 2).casefold()
        metric_near = _window(str(answer), match.start(), match.end(), 1, 1).casefold()
        named = [owner for owner in owners if any(
            re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", names_near) for name in owner["names"]
        )]
        if named and not any(number in owner["numbers"] for owner in named):
            label = named[0]["names"][0]
            problems.append(f"{label} is not the row that contains {match.group()}")
        mentioned = set()
        for word, columns in METRIC_WORDS:
            if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", metric_near):
                mentioned |= columns
        if not mentioned:
            continue
        pool = named or owners
        columns_for_number = set()
        for owner in pool:
            columns_for_number |= owner["numbers"].get(number, set())
        if columns_for_number <= SEASON_COLUMNS:
            continue
        if columns_for_number and columns_for_number.isdisjoint(mentioned):
            problems.append(f"{match.group()} is {', '.join(sorted(columns_for_number))}, not {', '.join(sorted(mentioned))}")
    return not problems, "; ".join(problems[:4])


def load_surnames():
    """Driver surnames for the faithfulness check.

    The gazetteer is the same list the preprocessing uses, so this does not
    open the temporary CSV retriever. Neo4j evaluation can score names without it.
    """
    from preprocessing.gazetteer import load_gazetteer

    drivers = load_gazetteer().get("drivers") or {}
    surnames = set()
    for driver in drivers.values():
        name = driver.get("name") or ""
        surname = name.split()[-1] if name else ""
        if surname:
            surnames.add(surname)
    return surnames


def mean(values):
    values = [value for value in values if isinstance(value, (int, float))]
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def summarise(records):
    """records are LLM calls that followed a correct retrieval."""
    by_model = {}
    for record in records:
        by_model.setdefault((record["model_id"], record["prompting"]), []).append(record)
    rows = []
    for (model_id, prompting), group in sorted(by_model.items()):
        rows.append({
            "model_id": model_id,
            "prompting": prompting,
            "n": len(group),
            "correctness": mean([1 if item["correct"] else 0 for item in group if item["correct"] is not None]),
            "faithfulness": mean([1 if item["faithful"] else 0 for item in group]),
            "mean_latency_ms": mean([item["latency_ms"] for item in group]),
            "mean_input_tokens": mean([item["input_tokens"] for item in group]),
            "mean_output_tokens": mean([item["output_tokens"] for item in group]),
            "api_errors": sum(1 for item in group if item.get("error")),
        })
    return rows
