"""
Embedding-based intent classifier (the neural approach).

    classify_embedding(message, entities=None, previous=None)
        -> {"intent", "metric", "follow_up", "score", "margin", "decided_by", "neighbours", "rules"}

How it decides:
1. Names and years are masked by their type ("the driver", "the team", "the circuit",
   "the grand prix", "that year"), so the model compares the question's wording, not
   which driver it names. The same masking is applied to the examples.
2. The masked message is embedded with all-MiniLM-L6-v2 and compared (cosine) with
   every example in intent_examples.json. An intent's score is the mean of its
   TOP_K best example similarities; out_of_scope uses only its best one
   (OOS_TOP_K), because its examples are all different topics.
3. Confident = best score >= MIN_SCORE and best - second >= MARGIN.
   Not confident -> the rule classifier's answer is used if it found keyword
   evidence, otherwise out_of_scope (low_confidence=True, so the app can ask to rephrase).
4. out_of_scope is never decided by similarity alone: it also needs the rule
   classifier to find no F1 question (rule intent out_of_scope) or no F1 name.
5. Follow-ups ("what about 2021?") are taken from the rule classifier, since
   they carry no wording to compare.
6. Metric: the intent's METRIC_K nearest examples vote (weighted by similarity);
   a metric with less than METRIC_SHARE of the vote gives "summary".

Calibrated on the 83 Phase 4 development questions (not the test set):
any MIN_SCORE from 0.3 to 0.7 gives the same result, MARGIN 0.04 is where the
fallback stops wrong low-margin answers; METRIC_K=5 with METRIC_SHARE=0.4 scored best.

Owner: Member 1 - Intent classification and entity extraction
"""

import json
import re
from pathlib import Path

import numpy as np

from .entities import extract_entities
from .intents import INTENTS, OUT_OF_SCOPE
from .rule_classifier import SUMMARY, classify_rules

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXAMPLES_PATH = Path(__file__).with_name("intent_examples.json")

TOP_K = 3           # examples averaged per intent
OOS_TOP_K = 1       # out_of_scope examples share no topic, so only the closest counts
MIN_SCORE = 0.5     # below this the embedding answer is not trusted
MARGIN = 0.04       # best intent must beat the second by this much
METRIC_K = 5        # nearest examples of the chosen intent that vote on the metric
METRIC_SHARE = 0.4  # vote share a metric needs, otherwise "summary"

MASKS = [("driver", "the driver"), ("driver_code", "the driver"), ("first_name", "the driver"),
         ("constructor", "the team"), ("circuit", "the circuit"), ("grand_prix", "the grand prix")]
YEAR_RE = re.compile(r"\b(?:19[5-9]\d|20\d\d)\b")


def mask(message, entities):
    """Replace every recognised name and year with its type."""
    text = message
    for m in sorted(entities["matches"], key=lambda m: -len(m["text"])):
        label = next((lab for kind, lab in MASKS if kind in m["as"]), None)
        if label:
            text = re.sub(rf"(?<!\w){re.escape(m['text'])}(?!\w)", label, text, flags=re.IGNORECASE)
    return YEAR_RE.sub("that year", text)


class EmbeddingClassifier:
    def __init__(self, model_name=MODEL_NAME, examples_path=EXAMPLES_PATH):
        from sentence_transformers import SentenceTransformer  # imported here: heavy
        self.model = SentenceTransformer(model_name)
        data = json.loads(Path(examples_path).read_text(encoding="utf-8"))
        self.texts, self.intents, self.metrics = [], [], []
        for intent, by_metric in data.items():
            if intent not in INTENTS:
                raise ValueError(f"Unknown intent in examples: {intent}")
            for metric, questions in by_metric.items():
                for q in questions:
                    self.texts.append(mask(q, extract_entities(q)))
                    self.intents.append(intent)
                    self.metrics.append(None if metric == "none" else metric)
        self.intents = np.array(self.intents)
        self.vectors = self.embed(self.texts)

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def scores(self, masked_text):
        sims = self.vectors @ self.embed([masked_text])[0]
        per_intent = {}
        for intent in INTENTS:
            k = OOS_TOP_K if intent == OUT_OF_SCOPE else TOP_K
            s = np.sort(sims[self.intents == intent])[::-1][:k]
            per_intent[intent] = float(s.mean())
        return sims, per_intent

    def metric(self, intent, sims):
        if not INTENTS[intent]["metrics"]:
            return None
        idx = [i for i in np.argsort(-sims) if self.intents[i] == intent][:METRIC_K]
        votes = {}
        for i in idx:
            votes[self.metrics[i]] = votes.get(self.metrics[i], 0.0) + max(float(sims[i]), 0.0)
        best = max(votes, key=votes.get)
        share = votes[best] / (sum(votes.values()) or 1.0)
        return best if share >= METRIC_SHARE else SUMMARY

    def classify(self, message, entities=None, previous=None):
        entities = entities or extract_entities(message)
        rules = classify_rules(message, entities, previous)
        masked = mask(message, entities)
        sims, per_intent = self.scores(masked)
        ranked = sorted(per_intent.items(), key=lambda kv: -kv[1])
        (top, best), (_, second) = ranked[0], ranked[1]
        result = {"intent": top, "metric": self.metric(top, sims), "follow_up": False,
                  "score": round(best, 4), "margin": round(best - second, 4),
                  "decided_by": "embedding", "low_confidence": False, "masked": masked,
                  "neighbours": [(self.texts[i], str(self.intents[i]), round(float(sims[i]), 3))
                                 for i in np.argsort(-sims)[:3]],
                  "scores": {k: round(v, 4) for k, v in ranked}, "rules": rules}

        if rules["follow_up"]:
            result.update(intent=rules["intent"], metric=rules["metric"], follow_up=True,
                          decided_by="rules_follow_up")
            return result

        confident = best >= MIN_SCORE and best - second >= MARGIN
        has_name = bool(entities["matches"])
        if confident and top == OUT_OF_SCOPE and (rules["intent"] == OUT_OF_SCOPE or not has_name):
            return result
        if confident and top != OUT_OF_SCOPE:
            return result

        # Not confident, or out_of_scope without a second signal
        if rules["intent"] != OUT_OF_SCOPE:
            result.update(intent=rules["intent"], metric=rules["metric"], decided_by="rules_fallback")
        else:
            result.update(intent=OUT_OF_SCOPE, metric=None, decided_by="rules_fallback",
                          low_confidence=not confident)
        return result


_instance = None


def get_classifier():
    """One shared model per process (loading takes a few seconds)."""
    global _instance
    if _instance is None:
        _instance = EmbeddingClassifier()
    return _instance


def classify_embedding(message, entities=None, previous=None):
    return get_classifier().classify(message, entities, previous)
