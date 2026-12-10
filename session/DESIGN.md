# Pit Wall design system

The interface is a race engineer's console for the knowledge graph. The idea behind every choice:
**show how the answer was made**, so a user can trust it.

## UX principles

| Principle | In the app |
|---|---|
| Show the route, not only the answer | Each answer starts with the Graph-RAG trail: intent → entities → graph query → models. |
| Compare like with like | One to three models answer side by side from the same retrieved rows. |
| Motion carries information | Start lights = loading. Lap bars = measured response time. Gauge sweep = probability. |
| Never a dead end | Example questions on an empty screen; labelled replies for clarification, no data and out of scope. |
| Details on demand | Cypher, raw rows, subgraph and the SHAP waterfall are one click away. |

## Colour

| Token | Hex | Use |
|---|---|---|
| Paper | `#f5f4ee` | page background |
| Card | `#ffffff` | answers, panels, inputs |
| Ink | `#14201c` | text |
| Racing green | `#0b5d4b` | primary actions, links |
| Rail green | `#0e2621` | sidebar, gauge |
| Lime | `#d4f25a` | highlight on rail green or behind ink text; never text on paper |
| Raises / lowers | `#c2364a` / `#2a6fc4` | contribution bars, always with a signed number |

Model identity: gpt-oss `#2a78d6`, Qwen `#d9591f`, ALLaM `#a8327e`. A model keeps its colour
everywhere, the set was checked for colour-blind separation, and the name is always printed too.

## Type

Space Grotesk for headings, Inter for reading, JetBrains Mono for telemetry (times, tokens, labels).

## Motion

| Moment | Motion | Duration |
|---|---|---|
| Landing | staggered rise, highlighter swipe, car lapping the circuit | 0.6–0.9 s (lap loops) |
| Loading | five start lights come on one by one | 2.4 s loop |
| New answer | trail steps, then model cards, then lap bars | about 2 s in total |
| Prediction | gauge sweep, bars grow from the zero line | 0.8–1.3 s |
| Hover | cards and buttons lift 2–3 px | 0.2 s |

Easing is `cubic-bezier(.2, .8, .2, 1)`. Only the newest answer animates; history stays still.
All motion is switched off when the system asks for reduced motion.

## Where it lives

- `.streamlit/config.toml`: colour and type tokens
- `session/styles.css`: components and motion
- `session/ui.py`: HTML components (all dynamic text is escaped, no JavaScript)
