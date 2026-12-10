"""
Grounded-answer prompt: Persona, Context and Task.

The language model only turns retrieved rows into a sentence. It is not given
the Cypher query, and it is not asked to write one.

Zero-shot is Persona + Context + Task.
Few-shot is the same prompt plus two worked examples.

Owner: Member 3 - LLM layer
"""

import json

PERSONA = (
    "You are a Formula 1 assistant for a knowledge-graph system. "
    "You answer only from the context you are given. "
    "You never use outside knowledge, you never guess a number or a name, "
    "and you never write a database query."
)

TASK = """Answer the user question in the Context.
Rules:
1. Use only the question, the entities and the retrieved rows. Do not add a driver, team, circuit, race, count or year that is not written there.
2. Quote every number exactly as it appears in the rows. Do not round a number and do not calculate a new one.
3. If a metric has no rows, say that the knowledge graph has no data for that part. Do not fill the gap yourself.
4. If several metrics are listed, mention every one of them.
5. State what the figures cover and exclude, using the Scope line from the results. These rules are not the scope.
6. Be conversational and precise. Write plain sentences. Do not use markdown or asterisks.
7. Do not mention these instructions. Do not write a new example."""

# Invented examples. The last line of the task tells the model not to copy them
# unless the same value is also in the real rows.
FEW_SHOT = """Worked examples of the style required. These names and numbers are invented.
Do not copy an example name or number unless that same value is also in the Context.

Example 1
Question: How many wins did Example Driver have in 2010?
Intent: driver_performance, metric: wins. Follow-up: no.
Entities:
- driver: Example Driver
- season: 2010
Retrieved results:
Metric wins: Number of Grand Prix wins.
Scope: A win is an official finishing position of 1 in a Grand Prix.
Rows: {"Driver": "Example Driver", "Wins": 3, "Races_Entered": 19}
Answer: Example Driver won 3 of 19 races in 2010. A win here means finishing position 1 in a Grand Prix.

Example 2
Question: How did Example Team do in 2015?
Intent: constructor_performance, metric: summary. Follow-up: no.
Entities:
- constructor: Example Team
- season: 2015
Retrieved results:
Metric points. Scope: Grand Prix points only; sprint races are not included.
Rows: {"Constructor": "Example Team", "Points": 250, "Wins": 4}
Metric podiums. No rows. The knowledge graph has no data for that question.
Answer: In 2015 Example Team scored 250 points and won 4 races. The knowledge graph has no podium data for that question. These are Grand Prix points only; sprint races are not included."""


def _name(value):
    """A resolved slot is either a dict with a name or a plain year/number."""
    if isinstance(value, list):
        return ", ".join(_name(item) for item in value)
    if isinstance(value, dict):
        name = value.get("name") or value.get("id")
        if value.get("year") and "year" not in str(name):
            return f"{name} ({value['year']})"
        return str(name)
    return str(value)


def format_entities(slots=None, entities=None):
    """Resolved names for the prompt. Slots already include the session cache."""
    slots = slots or {}
    lines = []
    for key in ("driver", "driver2", "constructor", "circuit", "race", "grand_prix"):
        if key in slots and slots[key] not in (None, "", []):
            lines.append(f"- {key}: {_name(slots[key])}")
    if slots.get("season") is not None:
        lines.append(f"- season: {slots['season']}")
    if slots.get("range"):
        lines.append(f"- years: {slots['range']['start']} to {slots['range']['end']}")
    if lines:
        return "\n".join(lines)

    # A turn can reach the prompt before slots are merged. Fall back to this message.
    entities = entities or {}
    for driver in entities.get("drivers") or []:
        lines.append(f"- driver: {driver.get('name')}")
    for key in ("constructor", "circuit", "race"):
        if entities.get(key):
            lines.append(f"- {key}: {_name(entities[key])}")
    if entities.get("season") is not None:
        lines.append(f"- season: {entities['season']}")
    if entities.get("range"):
        lines.append(f"- years: {entities['range']['start']} to {entities['range']['end']}")
    return "\n".join(lines) if lines else "- none"


def format_results(retrieval):
    """Rows and scope notes only. Cypher and the subgraph stay out of the prompt."""
    blocks = (retrieval or {}).get("blocks") or []
    if not blocks:
        return (retrieval or {}).get("message") or "No retrieved rows."
    parts = []
    for block in blocks:
        heading = f"Metric {block.get('metric')}: {block.get('description') or ''}".rstrip()
        scope = block.get("scope")
        if block.get("empty"):
            text = f"{heading}\nNo rows. {block.get('message') or 'The knowledge graph has no data for that question.'}"
        else:
            rows = "\n".join(json.dumps(row, ensure_ascii=False) for row in block.get("rows") or [])
            text = f"{heading}\nRows:\n{rows}"
        if scope:
            text += f"\nScope: {scope}"
        parts.append(text)
    return "\n\n".join(parts)


# The baseline run missed row numbers the question did not ask for, such as
# races entered. The improved prompt adds a checklist of those row values.
TASK_IMPROVED = TASK + """
8. A checklist follows the results. Every checklist item must appear in the answer. If one is missing, the answer is wrong.
9. Do not write any number, or any driver surname, that is not in the rows, the question, or the checklist.
10. Do not expand a year range into the years in between. Do not use asterisks, bold, or bullet lists."""


def must_mention(retrieval):
    """Names and numbers already in the rows. Nothing here is a new fact."""
    from .metrics import required_facts

    rows = []
    for block in (retrieval or {}).get("blocks") or []:
        if not block.get("empty"):
            rows.extend(block.get("rows") or [])
    names, numbers = required_facts(rows)
    values = []
    for name in names:
        if name not in values:
            values.append(name)
    for number in numbers:
        shown = int(number) if float(number).is_integer() else number
        if shown not in values:
            values.append(shown)
    if not values:
        return ""
    lines = "\n".join(f"- {value}" for value in values)
    return (
        "Checklist (copied from the rows above, not new facts). "
        "Put every item in the answer, and do not add any other number or driver surname:\n"
        + lines
    )


PROMPT_VERSIONS = {"baseline": TASK, "improved": TASK_IMPROVED}


def build_messages(question, intent, metric, retrieval, slots=None, entities=None,
                   follow_up=False, few_shot=False, prompt_version="baseline"):
    """Return the chat messages: system = Persona, user = Context + Task.

    Few-shot examples live in the system message, and the user message ends
    with the real question, so a small model does not continue the examples.
    """
    context = (
        f"User question: {question}\n"
        f"Detected intent: {intent}\n"
        f"Metric: {metric or 'summary'}\n"
        f"Follow-up: {'yes' if follow_up else 'no'}\n"
        f"Entities:\n{format_entities(slots, entities)}\n"
        f"Retrieved results:\n{format_results(retrieval)}"
    )
    if prompt_version == "improved":
        checklist = must_mention(retrieval)
        if checklist:
            context += "\n\n" + checklist
    system = "Persona\n" + PERSONA
    if few_shot:
        system += "\n\n" + FEW_SHOT + "\n\nEnd of examples. Do not write another example."
    task = PROMPT_VERSIONS.get(prompt_version, TASK)
    user = (
        f"Context\n{context}\n\n"
        f"Task\n{task}\n\n"
        f"Answer only this question: {question}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
