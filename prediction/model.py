"""
The saved Milestone 1 podium model: load once, score one row, explain it with live SHAP.

Nothing is fitted here. The model (shallow Keras network), its preprocessing (median imputer +
standard scaler, fitted on 2003-2019 in Milestone 1), the threshold (0.19, chosen on validation F1)
and the SHAP background rows are all read from artifacts/.

    m = PodiumModel.load()
    out = m.predict(values)       # refuses invalid input: {"ok": False, "errors": [...]}
    out["probability"], out["predicted_podium"], out["contributions"]

Owner: Member 2 - Graph retrieval / prediction
"""

import json
import os
from functools import lru_cache

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd

from .features import ARTIFACTS, FEATURES, LABELS, to_row, validate

POST_RACE_FIELDS = {"position", "positionText", "positionOrder", "points", "laps", "time", "milliseconds",
                    "fastestLap", "rank", "fastestLapTime", "fastestLapSpeed", "statusId", "status", "podium"}


class PodiumModel:
    def __init__(self, network, imputer, scaler, threshold, background, manifest, global_importance):
        self.network = network
        self.imputer = imputer
        self.scaler = scaler
        self.threshold = float(threshold)
        self.background = background
        self.manifest = manifest
        self.global_importance = global_importance
        self.name = manifest["selected_model"]

    @classmethod
    def load(cls, folder=ARTIFACTS):
        import tensorflow as tf  # imported lazily: the chat view does not need it

        manifest = json.loads((folder / "m3_manifest.json").read_text())
        if manifest["features"] != FEATURES:
            raise ValueError("artifacts were saved for a different feature list")
        prep = joblib.load(folder / "neural_preprocessing.joblib")
        network = tf.keras.models.load_model(folder / "shallow_neural_network.keras", compile=False)
        background = pd.read_csv(folder / "shap_background.csv")[FEATURES]
        importance = pd.read_csv(folder / "global_shap_importance.csv")
        return cls(network, prep["imputer"], prep["scaler"], manifest["threshold"], background, manifest,
                   importance)

    # ---- probability -------------------------------------------------------------------
    def probability(self, frame):
        """Positive-class probability for a DataFrame with the 19 features (NaN allowed)."""
        frame = pd.DataFrame(frame, columns=FEATURES)
        values = self.scaler.transform(self.imputer.transform(frame)).astype("float32")
        return self.network(values, training=False).numpy().reshape(-1)

    # ---- SHAP: same setup as Milestone 1 Task 6 ------------------------------------------
    def explainer(self):
        """A fresh, seeded explainer per call, so the same row always gets the same explanation."""
        import shap

        cfg = self.manifest["shap"]
        masker = shap.maskers.Independent(self.background, max_samples=cfg["background_rows"])
        return shap.Explainer(self.probability, masker, algorithm=cfg["algorithm"],
                              feature_names=FEATURES, seed=cfg["seed"])

    def explain(self, row):
        """Local SHAP values for one row (permutation explainer, 50 training rows as background,
        max_evals = 2 * 19 + 1, as in Milestone 1; seeded for reproducibility)."""
        explanation = self.explainer()(row, max_evals=self.manifest["shap"]["max_evals"])
        return explanation[0]

    # ---- one prediction ------------------------------------------------------------------
    def predict(self, values, explain=True):
        leaked = sorted(set(values) & POST_RACE_FIELDS)
        if leaked:
            return {"ok": False, "errors": [f"Post-race field(s) {leaked} are not known before the race."]}
        errors = validate(values)
        if errors:
            return {"ok": False, "errors": errors}
        row = to_row(values)
        probability = float(self.probability(row)[0])
        out = {
            "ok": True,
            "model": self.name,
            "probability": round(probability, 4),
            "threshold": self.threshold,
            "predicted_podium": int(probability >= self.threshold),
            "predicted_class": "podium" if probability >= self.threshold else "not podium",
            "warnings": self._warnings(row),
        }
        if explain:
            exp = self.explain(row)
            contrib = pd.DataFrame({
                "feature": FEATURES,
                "label": [LABELS[f] for f in FEATURES],
                "value": row.iloc[0].to_numpy(),
                "contribution": exp.values,
            }).sort_values("contribution", ascending=False).reset_index(drop=True)
            out.update(
                base_value=round(float(exp.base_values), 4),
                contributions=contrib.round(4).replace({np.nan: None}).to_dict("records"),
                explanation=exp,
            )
        return out

    def _warnings(self, row):
        r = row.iloc[0]
        limit = self.manifest["no_time_min_grid"]
        if r["has_q_time"] == 0 and r["grid_model"] < limit:
            return [f"No qualifying lap time but grid P{int(r['grid_model'])}: in training every driver without "
                    f"a lap time started P{limit} or lower, so this probability is an extrapolation."]
        return []


def top_contributions(contributions, k=3):
    """Strongest positive and negative local contributions (lists of dicts)."""
    pos = [c for c in contributions if c["contribution"] > 0][:k]
    neg = sorted([c for c in contributions if c["contribution"] < 0], key=lambda c: c["contribution"])[:k]
    return pos, neg


def waterfall_figure(prediction, max_display=12):
    """Matplotlib figure of the local SHAP explanation (for the prediction view)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    import shap

    exp = prediction["explanation"]
    exp = type(exp)(values=exp.values, base_values=exp.base_values, data=exp.data,
                    feature_names=[LABELS[f] for f in FEATURES])
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 6)
    fig.tight_layout()
    return fig


@lru_cache(maxsize=1)
def get_model():
    """Load the model once per process (Streamlit: wrap in st.cache_resource)."""
    return PodiumModel.load()
