"""
Rule-based intent classifier (baseline).

    classify_rules(message, entities=None, previous=None)
        -> {"intent", "metric", "follow_up", "scores", "evidence"}

How it decides:
1. Weighted keyword patterns add points to intents (INTENT_PATTERNS).
2. Generic result words (wins, points, podiums, results...) add points to the
   intent the extracted entities point to (2 drivers -> head_to_head, a driver ->
   driver_performance, a team -> constructor_performance, a race/circuit ->
   race_facts, only a season -> season_history).
3. Entity cues add small points (ENTITY_CUES).
4. Highest score wins; ties go to the earlier intent in PRIORITY.
5. No keyword evidence: a follow-up keeps the previous intent and metric
   ("what about 2021?", "and Norris?"); a bare name gets that entity's
   summary intent; anything else is out_of_scope.
6. Off-topic cues (weather, football, salary...) give out_of_scope unless a
   strong F1 keyword (score >= STRONG) is present.
7. The metric is the first METRIC_PATTERNS match of the chosen intent;
   no match -> "summary" (all metrics of that intent are answered).

Owner: Member 1 - Intent classification and entity extraction
"""

import re

from .entities import STOPWORDS, extract_entities
from .gazetteer import normalize
from .intents import (CONSTRUCTOR_PERFORMANCE, DRIVER_PERFORMANCE, DRIVER_PROFILE, HEAD_TO_HEAD,
                      INTENTS, OUT_OF_SCOPE, PIT_STOPS, PODIUM_PREDICTION, QUALIFYING_GRID,
                      RACE_FACTS, SEASON_HISTORY)

SUMMARY = "summary"
STRONG = 3          # a keyword score this high beats off-topic cues
GENERIC_WEIGHT = 2  # weight of generic result words, given to the entity-routed intent


def _p(pattern):
    return re.compile(pattern)


# (pattern, weight) per intent, matched on the normalized message
INTENT_PATTERNS = {
    PODIUM_PREDICTION: [
        (_p(r"\bpredict\w*|\bforecast\w*|\bprobabilit\w*|\bchances?\b|\blikel(?:y|ihood)\b|\bodds\b"), 4),
        (_p(r"\b(?:will|would|could|can)\b.*\b(?:podium|top 3|top three|finish)"), 3),
        (_p(r"\bif\b.*\b(?:starts?|starting|qualif\w*)\b"), 2),
    ],
    HEAD_TO_HEAD: [
        (_p(r"\bvs\b|\bversus\b|\bhead to head\b"), 4),
        (_p(r"\bcompar\w*"), 3),
        (_p(r"\bahead of\b|\bfinished ahead\b|\bmore often\b|\bout ?qualif\w*|\bbeat\b"), 2),
        (_p(r"\bteammates?\b|\bshared? races\b|\braced together\b|\bshare\w*\b"), 2),
    ],
    DRIVER_PROFILE: [
        (_p(r"\bnationality\b|\bwhere (?:is|was|does|did) \w+(?: \w+)? (?:come )?from\b|\b(?:which|what) country\b.*\bfrom\b"), 4),
        (_p(r"\bborn\b|\bbirth\w*|\bhow old\b|\bage\b"), 4),
        (_p(r"\bdebut\w*|\bfirst (?:f1 )?(?:race|grand prix|start)\b|\bstart(?:ed)? (?:his|her) career\b"), 4),
        (_p(r"\bfirst (?:win|victory|grand prix win|race win)\b"), 5),
        (_p(r"^who (?:is|was) \w+(?: \w+)?$|\bprofile\b|\bbiography\b"), 2),
    ],
    PIT_STOPS: [
        (_p(r"\bpit ?stops?\b|\bpit\w*\b"), 4),
        (_p(r"\bstops?\b"), 2),
    ],
    QUALIFYING_GRID: [
        (_p(r"\bqualif\w*|\bq3\b"), 3),
        (_p(r"\bpoles?\b|\bpole position\b|\bpole sitter\b|\bpolesitter\b"), 3),
        (_p(r"\bgrid\b"), 2),
        (_p(r"\b(?:positions?|places?) gained\b|\bgain\w* (?:the most )?(?:positions?|places?)\b|\bclimb\w*"), 3),
    ],
    SEASON_HISTORY: [
        (_p(r"\bchampion\w*|\btitles?\b|\bstandings?\b"), 3),
        (_p(r"\bhow many drivers\b|\bnumber of drivers\b|\bdrivers (?:raced|competed|took part|were there)\b"), 4),
        (_p(r"\b(?:chang|switch|mov)\w* teams?\b|\bteam changes?\b|\btransfers?\b"), 4),
        (_p(r"\bpoints leader\b|\bled the\b|\bmost points\b|\btop (?:team|constructor|driver)\b"), 2),
    ],
    RACE_FACTS: [
        (_p(r"\bwho won\b|\bwinner\b|\bwho finished (?:first|second|third)\b|\bwho (?:was|were|finished) on the podium\b"), 2),
        (_p(r"\bhow many (?:races|times|grands? prix)\b.*\b(?:held|hosted|host)\b|\b(?:held|hosted)\b"), 3),
        (_p(r"\bwhere is\b|\blocated\b|\blocation\b|\b(?:which|what) (?:country|city)\b(?!.*\bfrom\b)"), 4),
    ],
    CONSTRUCTOR_PERFORMANCE: [
        (_p(r"\breliab\w*|\bdnfs?\b|\bretire\w*|\bretirements?\b|\bmechanical\b|\bfailures?\b|\bbreakdowns?\b"), 3),
    ],
    DRIVER_PERFORMANCE: [
        (_p(r"\baverage finish\w*|\bavg finish\w*|\baverage (?:race )?position\b|\bon average\b"), 2),
    ],
}

GENERIC_RESULTS = _p(r"\bwins?\b|\bwon\b|\bwinning\b|\bvictor\w*|\bpoints?\b|\bpodiums?\b|\bfinish\w*|"
                     r"\bresults?\b|\bperform\w*|\bstats?\b|\bstatistics\b|\brecord\b|\bcareer\b|"
                     r"\bhow (?:did|has|have|well)\b.*\b(?:do|done|did|go|went)\b|\bscor\w*|"
                     r"\bstrong\w*|\bdominan\w*|\bsuccess\w*|\bcame (?:first|second|third)\b|\btop (?:3|three|10|ten)\b")

# "Tell me about X": goes to the summary intent of the named entity
SUMMARY_CUE = _p(r"\btell me about\b|\bbackground\b|\boverview\b|\binfo\w*\b|\bwhat do you know about\b")

# Clearly not answerable from the F1 knowledge graph
OFF_TOPIC = _p(r"\bweather\b|\brain\w*|\btemperature\b|\brecipes?\b|\bcook\w*|\bmovies?\b|\bfilms?\b|"
               r"\bsongs?\b|\bmusic\b|\bfootball\b|\bsoccer\b|\bbasketball\b|\bnba\b|\bnfl\b|\btennis\b|"
               r"\bcricket\b|\bgolf\b|\bmotogp\b|\bnascar\b|\bindycar\b|\bformula e\b|\bworld cup\b|"
               r"\bsalar\w*|\bnet worth\b|\bcontract\w*|\bwife\b|\bgirlfriend\b|\bmarried\b|\bheight\b|"
               r"\btall\b|\binstagram\b|\btwitter\b|\btiktok\b|\btickets?\b|\bprice\w*|\bstocks?\b|"
               r"\bcrypto\w*|\bbitcoin\b|\bpython\b|\bjavascript\b|\bcode\b|\bhomework\b|\bcapital of\b|"
               r"\btranslate\b|\bjoke\b|\bpoem\b|\bpresident\b|\bnews\b")

FOLLOW_UP = _p(r"^(?:and|what about|how about|same for|and what about|ok and|now|also)\b|"
               r"\b(?:instead|same question|as well|too)\b")
FOLLOW_UP_WORDS = {"and", "what", "about", "how", "same", "for", "ok", "now", "also", "instead",
                   "question", "as", "well", "too", "then"}

# Ties go to the earlier intent
PRIORITY = [PODIUM_PREDICTION, HEAD_TO_HEAD, DRIVER_PROFILE, PIT_STOPS, QUALIFYING_GRID,
            SEASON_HISTORY, RACE_FACTS, CONSTRUCTOR_PERFORMANCE, DRIVER_PERFORMANCE]

# Metric = first match in this order; no match -> "summary"
METRIC_PATTERNS = {
    DRIVER_PERFORMANCE: [
        ("avg_finish", _p(r"\baverage\b|\bavg\b|\bon average\b|\btypical\w* (?:finish|position)\b")),
        ("podiums", _p(r"\bpodiums?\b|\btop (?:3|three)\b")),
        ("wins", _p(r"\bwins?\b|\bwon\b|\bvictor\w*|\bwinning\b")),
        ("points", _p(r"\bpoints?\b|\bscor\w*")),
    ],
    CONSTRUCTOR_PERFORMANCE: [
        ("reliability", _p(r"\breliab\w*|\bdnfs?\b|\bretire\w*|\bretirements?\b|\bmechanical\b|\bfailures?\b|\bbreakdowns?\b|\bfinish\w* rate\b")),
        ("podiums", _p(r"\bpodiums?\b|\btop (?:3|three)\b")),
        ("wins", _p(r"\bwins?\b|\bwon\b|\bvictor\w*")),
        ("points", _p(r"\bpoints?\b|\bscor\w*")),
    ],
    HEAD_TO_HEAD: [
        ("shared_races", _p(r"\bshared? races\b|\bshare\w*\b|\braced together\b|\bsame races?\b|\bhow many races\b.*\b(?:both|together)\b|\braces together\b")),
        ("quali_ahead", _p(r"\bqualif\w*|\bout ?qualif\w*|\bgrid\b")),
        ("points", _p(r"\bpoints?\b|\bscor\w*")),
        ("finish_ahead", _p(r"\bahead\b|\bbeat\b|\bmore often\b|\bfinish\w*|\bbetter\b")),
    ],
    RACE_FACTS: [
        ("circuit_location", _p(r"\bwhere is\b|\blocated\b|\blocation\b|\bwhich (?:country|city)\b")),
        ("races_at_circuit", _p(r"\bhow many (?:races|times|grands? prix)\b|\b(?:held|hosted|host)\b")),
        ("podium", _p(r"\bpodium\b|\btop (?:3|three)\b|\bfinished (?:second|third)\b")),
        ("winner", _p(r"\bwho won\b|\bwinner\b|\bwon\b|\bwin\b|\bcame first\b|\bfinished first\b")),
    ],
    QUALIFYING_GRID: [
        ("pole_sitter", _p(r"\bwho (?:was|took|got|had|started)(?: on)? (?:the )?pole\b|\bpole ?sitter\b|"
                           r"\bwho qualified (?:first|on pole|fastest)\b|\bwho started (?:first|from pole)\b")),
        ("q3_appearances", _p(r"\bq3\b|\btop (?:10|ten) in qualifying\b")),
        ("grid_gain", _p(r"\bgain\w*|\bclimb\w*|\bovertak\w*|\b(?:positions?|places?) (?:made|gained)\b")),
        ("poles", _p(r"\bpoles?\b|\bpole positions?\b")),
    ],
    PIT_STOPS: [
        ("team_fastest", _p(r"\b(?:team|constructor)\b.*\b(?:fastest|quickest|shortest)\b|"
                            r"\b(?:fastest|quickest|shortest)\b.*\b(?:team|constructor)\b")),
        ("avg_stops", _p(r"\baverage\b|\bavg\b|\bper (?:race|driver)\b|\bon average\b")),
        ("driver_stops", _p(r"\bhow many (?:times|stops|pit stops)\b.*\b(?:did|does)\b|\b(?:his|her)\b.*\bstops?\b")),
        ("fastest_stop", _p(r"\bfastest\b|\bquickest\b|\bshortest\b")),
    ],
    SEASON_HISTORY: [
        ("team_changes", _p(r"\b(?:chang|switch|mov)\w* teams?\b|\bteam changes?\b|\btransfers?\b")),
        ("drivers_count", _p(r"\bhow many drivers\b|\bnumber of drivers\b|\bdrivers (?:raced|competed|took part|were there)\b")),
        ("constructor_leader", _p(r"\bconstructors? (?:championship|title|champions?|standings)\b|"
                                  r"\bwhich (?:team|constructor)\b|\btop (?:team|constructor)\b")),
        ("points_leader", _p(r"\bchampion\w*|\btitles?\b|\bmost points\b|\bpoints leader\b|\bled\b|\bstandings?\b|\bwon\b")),
    ],
    DRIVER_PROFILE: [
        ("first_win", _p(r"\bfirst (?:win|victory|grand prix win|race win)\b")),
        ("debut", _p(r"\bdebut\w*|\bfirst (?:f1 )?(?:race|grand prix|start)\b|\bstart(?:ed)? (?:his|her) career\b")),
        ("age_dob", _p(r"\bborn\b|\bbirth\w*|\bhow old\b|\bage\b")),
        ("nationality", _p(r"\bnationality\b|\bfrom\b|\bcountry\b")),
    ],
}


def _counts(entities):
    amb = entities["ambiguous"]
    n_drivers = len(entities["drivers"]) + len(amb.get("driver", []))
    return {
        "drivers": n_drivers,
        "constructor": bool(entities["constructor"] or amb.get("constructor")),
        "race": bool(entities["race"] or entities["grand_prix"] or entities["race_candidates"]),
        "circuit": bool(entities["circuit"] or amb.get("circuit")),
        "time": entities["season"] is not None or bool(entities["range"]),
        "pronoun_driver": "driver" in entities["pronouns"],
    }


def _route_generic(c, previous):
    """Which intent generic result words belong to, from the entities."""
    if c["drivers"] >= 2:
        return HEAD_TO_HEAD
    if c["drivers"] == 1:
        return DRIVER_PERFORMANCE
    if c["constructor"]:
        return CONSTRUCTOR_PERFORMANCE
    if c["race"] or c["circuit"]:
        return RACE_FACTS
    if c["pronoun_driver"]:
        return DRIVER_PERFORMANCE
    if previous and previous.get("intent") in (DRIVER_PERFORMANCE, CONSTRUCTOR_PERFORMANCE,
                                               HEAD_TO_HEAD, RACE_FACTS, SEASON_HISTORY):
        return previous["intent"]
    if c["time"]:
        return SEASON_HISTORY
    return DRIVER_PERFORMANCE


def _only_names(text, entities):
    """True if the message is only names, years, stopwords and follow-up words."""
    rest = text
    for m in entities["matches"]:
        rest = re.sub(rf"\b{re.escape(normalize(m['text']))}\b", " ", rest)
    rest = re.sub(r"\b(?:19|20)\d\d\b|\bp?\d{1,2}(?:st|nd|rd|th)?\b", " ", rest)
    return all(w in STOPWORDS or w in FOLLOW_UP_WORDS for w in rest.split())


def _summary_intent(c):
    """A bare name with no question words."""
    if c["drivers"] >= 2:
        return HEAD_TO_HEAD
    if c["drivers"] == 1:
        return DRIVER_PROFILE
    if c["constructor"]:
        return CONSTRUCTOR_PERFORMANCE
    if c["race"] or c["circuit"]:
        return RACE_FACTS
    if c["time"]:
        return SEASON_HISTORY
    return None


PERFORMANCE = (DRIVER_PERFORMANCE, CONSTRUCTOR_PERFORMANCE, HEAD_TO_HEAD)


def _follow_up_intent(previous, c):
    """Keep the previous intent, but move between the performance intents when the
    follow-up swaps the kind of entity ("Ferrari instead" after a driver question)."""
    intent = previous["intent"]
    if intent not in PERFORMANCE:
        return intent
    if c["constructor"] and not c["drivers"]:
        return CONSTRUCTOR_PERFORMANCE
    if c["drivers"] >= 2:
        return HEAD_TO_HEAD
    if c["drivers"] == 1 and intent == CONSTRUCTOR_PERFORMANCE:
        return DRIVER_PERFORMANCE
    return intent


def detect_metric(intent, text):
    for metric, pattern in METRIC_PATTERNS.get(intent, []):
        if pattern.search(text):
            return metric
    return SUMMARY if INTENTS[intent]["metrics"] else None


def classify_rules(message, entities=None, previous=None):
    """previous: {"intent", "metric"} of the last answered turn (from the session cache)."""
    text = normalize(message)
    entities = entities or extract_entities(message)
    c = _counts(entities)
    has_entity = c["drivers"] or c["constructor"] or c["race"] or c["circuit"] or c["time"]

    scores = {intent: 0 for intent in PRIORITY}
    evidence = []
    for intent, rules in INTENT_PATTERNS.items():
        for pattern, weight in rules:
            m = pattern.search(text)
            if m:
                scores[intent] += weight
                evidence.append((intent, m.group(), weight))
    generic = GENERIC_RESULTS.search(text)
    if generic:
        target = _route_generic(c, previous)
        scores[target] += GENERIC_WEIGHT
        evidence.append((target, generic.group(), GENERIC_WEIGHT))
    cue = SUMMARY_CUE.search(text)
    if cue and _summary_intent(c):
        target = _summary_intent(c)
        scores[target] += GENERIC_WEIGHT
        evidence.append((target, cue.group(), GENERIC_WEIGHT))
    keyword_best = max(scores.values())

    # Entity cues (only break ties between keyword-supported intents)
    if keyword_best > 0:
        if c["drivers"] >= 2:
            scores[HEAD_TO_HEAD] += 3
        elif c["drivers"] == 1:
            scores[DRIVER_PERFORMANCE] += 1
        if c["constructor"] and not c["drivers"]:
            scores[CONSTRUCTOR_PERFORMANCE] += 1
        if (c["race"] or c["circuit"]) and not c["drivers"] and not c["constructor"]:
            scores[RACE_FACTS] += 1

    result = {"intent": OUT_OF_SCOPE, "metric": None, "follow_up": False,
              "scores": {k: v for k, v in scores.items() if v}, "evidence": evidence}

    off_topic = OFF_TOPIC.search(text)
    if off_topic and keyword_best < STRONG:
        result["evidence"].append((OUT_OF_SCOPE, off_topic.group(), 0))
        return result

    if keyword_best == 0:
        names_only = _only_names(text, entities)
        if previous and previous.get("intent") not in (None, OUT_OF_SCOPE) and has_entity and (
                FOLLOW_UP.search(text) or names_only):
            intent = _follow_up_intent(previous, c)
            metric = previous.get("metric")
            if metric not in INTENTS[intent]["metrics"]:
                metric = detect_metric(intent, text)
            result.update(intent=intent, metric=metric, follow_up=True)
            return result
        if has_entity and names_only:
            intent = _summary_intent(c)
            result.update(intent=intent, metric=detect_metric(intent, text))
        return result

    intent = max(PRIORITY, key=lambda i: (scores[i], -PRIORITY.index(i)))
    result.update(intent=intent, metric=detect_metric(intent, text))
    return result
