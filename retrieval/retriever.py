"""
Graph retrieval: run the Cypher template for each metric and package the result.

    r = Retriever.from_config()                    # reads config.txt (URI, USERNAME, PASSWORD[, DATABASE])
    out = r.retrieve(intent, metrics, params)      # metrics and params from pipeline.check_required()
    out["blocks"]   # one block per metric, see README "Retrieval output"
    out["empty"]    # True when no block has rows
    out["message"]  # refusal / no-data text when there is nothing to show, else None

The LLM never writes Cypher: it only sees the rows returned here.

Owner: Member 2 - Graph retrieval
"""

import os
import time
from pathlib import Path

from neo4j import GraphDatabase, Result
from neo4j.exceptions import Neo4jError, ServiceUnavailable, AuthError
from neo4j.time import Date, DateTime, Duration, Time

from .templates import ALL_PARAMS, BY_NAME, DEFAULT_EMPTY, FACT_TEMPLATES, get_template

REPO_ROOT = Path(__file__).resolve().parent.parent

OUT_OF_SCOPE_MESSAGE = (
    "Sorry, I don't have the knowledge to answer that. I can only answer Formula 1 questions that the "
    "knowledge graph covers (1950-2024): driver and team results, head-to-heads, race winners and podiums, "
    "circuits, qualifying and grid, pit stops (2011-2024), season standings and driver profiles."
)
PREDICTION_MESSAGE = "This is a podium-prediction request: it is handled by the prediction view, not by retrieval."


class RetrievalError(RuntimeError):
    """The graph could not be queried (connection, authentication or Cypher error)."""


# --------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------
def read_config(path=None):
    """KEY=VALUE lines, read by key (same format as the Milestone 2 config.txt).

    Lookup order: explicit path, $NEO4J_CONFIG, <repo>/config.txt."""
    path = Path(path or os.environ.get("NEO4J_CONFIG") or REPO_ROOT / "config.txt")
    if not path.exists():
        raise RetrievalError(f"Neo4j config not found at {path}. Copy config.example.txt to config.txt.")
    config = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    missing = [k for k in ("URI", "USERNAME", "PASSWORD") if not config.get(k)]
    if missing:
        raise RetrievalError(f"config.txt is missing {', '.join(missing)}")
    return config


# --------------------------------------------------------------------------------------
# value conversion (rows must be JSON-serialisable for the log and the LLM prompt)
# --------------------------------------------------------------------------------------
def _plain(value, round_floats=True):
    if isinstance(value, (Date, DateTime, Time)):
        return value.iso_format()
    if isinstance(value, Duration):
        return str(value)
    if isinstance(value, float) and round_floats:
        return round(value, 4)
    if isinstance(value, list):
        return [_plain(v, round_floats) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v, round_floats) for k, v in value.items()}
    return value


# --------------------------------------------------------------------------------------
# subgraph (nodes + edges + relationship statements) for list-type answers
# --------------------------------------------------------------------------------------
NODE_KEYS = {"Driver": "driverId", "Constructor": "constructorId", "Circuit": "circuitId", "Season": "year",
             "Status": "statusId", "Race": "raceId", "Result": "resultId", "Qualifying": "qualifyId",
             "PitStop": "eventId"}


def node_caption(label, props):
    """Short human-readable name of a node."""
    if label == "Driver":
        return f"{props.get('forename', '')} {props.get('surname', '')}".strip()
    if label == "Constructor":
        return props.get("constructor_name", "")
    if label == "Circuit":
        return props.get("circuit_name", "")
    if label == "Season":
        return str(props.get("year"))
    if label == "Status":
        return props.get("status", "")
    if label == "Race":
        return f"{props.get('year')} {props.get('name')}"
    if label == "Result":
        return f"Result P{props.get('positionText')} (grid {props.get('grid')})"
    if label == "Qualifying":
        return f"Qualifying P{props.get('position')}"
    if label == "PitStop":
        return f"Pit stop {props.get('stop')} (lap {props.get('lap')}, {props.get('duration')} s)"
    return label


def graph_to_subgraph(graph):
    """neo4j.graph.Graph -> {"nodes", "edges", "statements"} with readable captions."""
    nodes, index = [], {}
    for n in graph.nodes:
        labels = sorted(n.labels)
        label = labels[0] if labels else "Node"
        props = _plain(dict(n), round_floats=False)
        index[n.element_id] = (label, node_caption(label, props))
        nodes.append({"id": n.element_id, "label": label, "labels": labels, "caption": index[n.element_id][1],
                      "key": f"{NODE_KEYS.get(label, 'id')}={props.get(NODE_KEYS.get(label, ''), '')}",
                      "properties": props})
    edges, statements = [], []
    for rel in graph.relationships:
        start, end = rel.start_node.element_id, rel.end_node.element_id
        s_label, s_cap = index.get(start, ("Node", start))
        e_label, e_cap = index.get(end, ("Node", end))
        edges.append({"id": rel.element_id, "source": start, "target": end, "type": rel.type,
                      "properties": _plain(dict(rel), round_floats=False),
                      "source_caption": s_cap, "target_caption": e_cap})
        statements.append(f"({s_label}: {s_cap})-[:{rel.type}]->({e_label}: {e_cap})")
    return {"nodes": nodes, "edges": edges, "statements": sorted(set(statements))}


# --------------------------------------------------------------------------------------
# retriever
# --------------------------------------------------------------------------------------
class Retriever:
    def __init__(self, uri, user, password, database=None):
        self.database = database or None
        try:
            self._driver = GraphDatabase.driver(uri, auth=(user, password))
        except ValueError as exc:
            raise RetrievalError(f"Bad Neo4j URI: {exc}") from exc

    @classmethod
    def from_config(cls, path=None):
        cfg = read_config(path)
        return cls(cfg["URI"], cfg["USERNAME"], cfg["PASSWORD"], cfg.get("DATABASE"))

    def close(self):
        self._driver.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def ping(self):
        """True if the database answers."""
        try:
            self._driver.verify_connectivity()
            return True
        except Exception:
            return False

    # ---- low level -----------------------------------------------------------------
    def _query(self, cypher, params, transformer=None):
        kwargs = {"database_": self.database}
        if transformer is not None:
            kwargs["result_transformer_"] = transformer
        try:
            return self._driver.execute_query(cypher, params, **kwargs)
        except (ServiceUnavailable, AuthError) as exc:
            raise RetrievalError(f"Cannot reach Neo4j: {exc}") from exc
        except Neo4jError as exc:
            raise RetrievalError(f"Cypher error: {exc}") from exc

    @staticmethod
    def full_params(params):
        """Every known parameter, absent ones as null (templates test `$x IS NULL`)."""
        full = {name: None for name in ALL_PARAMS}
        full.update({k: v for k, v in (params or {}).items() if k in full})
        return full

    # ---- one template --------------------------------------------------------------
    def run_template(self, template, params):
        """Execute one template and return its block (a plain, JSON-serialisable dict)."""
        full = {name: (params or {}).get(name) for name in template.params_used}
        cypher = template.cypher.strip()
        graph_cypher = template.graph_cypher.strip() if template.graph_cypher else None
        started = time.perf_counter()
        records, _, keys = self._query(cypher, full)
        raw_rows = [{k: _plain(rec[k], round_floats=False) for k in keys} for rec in records]
        rows = [{k: _plain(rec[k]) for k in keys} for rec in records]
        empty = not rows
        if not empty and template.empty_when_zero:
            empty = not rows[0].get(template.empty_when_zero)
            if empty:
                rows = []
        subgraph = None
        if graph_cypher and not empty:
            subgraph = graph_to_subgraph(self._query(graph_cypher, full, Result.graph))
        return {
            "template": template.name,
            "intent": template.intent,
            "metric": template.metric,
            "description": template.description,
            "cypher": cypher,
            "graph_cypher": graph_cypher,
            "graph_cypher_executed": subgraph is not None,
            "params": full,
            "columns": list(keys),
            "rows": rows,
            "raw_rows": raw_rows,
            "empty": empty,
            "message": (template.empty_message or DEFAULT_EMPTY) if empty else None,
            "scope": template.scope,
            "is_graph": template.is_graph,
            "subgraph": subgraph,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    # ---- question answering --------------------------------------------------------
    def retrieve(self, intent, metrics, params):
        """Run the template of every metric. Never asks the LLM to fill gaps: an empty
        result carries the template's no-data message."""
        if intent == "out_of_scope":
            return {"intent": intent, "blocks": [], "empty": True, "refused": True,
                    "message": OUT_OF_SCOPE_MESSAGE}
        if intent == "podium_prediction":
            return {"intent": intent, "blocks": [], "empty": True, "refused": False,
                    "message": PREDICTION_MESSAGE}
        blocks = []
        for metric in metrics or []:
            template = get_template(intent, metric)
            if template is None:
                raise RetrievalError(f"No template for intent={intent!r}, metric={metric!r}")
            blocks.append(self.run_template(template, params))
        empty = all(b["empty"] for b in blocks)
        message = None
        if not blocks:
            message = DEFAULT_EMPTY
        elif empty:
            message = " ".join(dict.fromkeys(b["message"] for b in blocks))
        return {"intent": intent, "blocks": blocks, "empty": empty, "refused": False, "message": message}

    # ---- pre-race facts for the prediction explainer ---------------------------------
    def prerace_facts(self, params, names=None):
        """Run the prediction fact templates (all restricted to races before $before_date)."""
        if not params.get("before_date"):
            raise ValueError("before_date (the scored race's date) is required for pre-race facts")
        chosen = [FACT_TEMPLATES[n] for n in (names or FACT_TEMPLATES)]
        return [self.run_template(t, params) for t in chosen]

    def run_named(self, name, params):
        return self.run_template(BY_NAME[name], params)


# --------------------------------------------------------------------------------------
# fallback wording (used when the LLM call fails: the user still sees the facts)
# --------------------------------------------------------------------------------------
def describe_block(block, max_rows=5):
    """A plain, deterministic reading of one block's rows, without any LLM."""
    if block["empty"]:
        return block["message"]
    lines = []
    for row in block["rows"][:max_rows]:
        parts = []
        for col in block["columns"]:
            value = row.get(col)
            if value is None or value == []:
                continue
            if isinstance(value, list):
                value = ", ".join(map(str, value[:10])) + (" …" if len(value) > 10 else "")
            parts.append(f"{col.replace('_', ' ')}: {value}")
        lines.append("; ".join(parts))
    more = len(block["rows"]) - max_rows
    if more > 0:
        lines.append(f"(+{more} more rows)")
    return "\n".join(lines)


def describe(result):
    """Fallback text for a whole retrieve() result."""
    if result["empty"] or not result["blocks"]:
        return result["message"]
    return "\n\n".join(describe_block(b) for b in result["blocks"])
