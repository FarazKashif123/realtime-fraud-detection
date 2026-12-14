"""Explain the model's decisions with SHAP values.

A SHAP value says how much one feature pushed a prediction towards fraud
(positive) or towards normal (negative). LightGBM computes them exactly with
``pred_contrib=True``, so no extra library is needed.

- explain_one(): the top reasons behind one transaction's score
- main(): a global chart of which features matter most on the test set,
  plus the reasons behind the highest-scored fraud in the test set
"""

from __future__ import annotations

import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraud_detection.config import PROJECT_ROOT  # noqa: E402
from fraud_detection.data.validate import FEATURES, TARGET  # noqa: E402

logger = logging.getLogger(__name__)
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm.joblib"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def shap_values(model, X: pd.DataFrame) -> pd.DataFrame:
    """One SHAP value per feature per row (the last 'bias' column is dropped)."""
    contrib = model.booster_.predict(X[FEATURES], pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=FEATURES, index=X.index)


def explain_one(model, row: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Top features that pushed this single transaction's score up or down."""
    values = shap_values(model, row).iloc[0]
    top = values.abs().sort_values(ascending=False).index[:top_k]
    return [
        {
            "feature": f,
            "value": float(row[f].iloc[0]),
            "impact": float(values[f]),
            "direction": "towards fraud" if values[f] > 0 else "towards normal",
        }
        for f in top
    ]


def plot_global_importance(shap_df: pd.DataFrame, top_k: int = 15) -> None:
    importance = shap_df.abs().mean().sort_values().tail(top_k)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(importance.index, importance.values, color="#C44E52")
    ax.set_xlabel("Mean |SHAP value| (average impact on the fraud score)")
    ax.set_title("What the model relies on most (test set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shap_importance.png", dpi=120)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL_PATH)
    test = pd.read_parquet(DATA_DIR / "test.parquet")

    shap_df = shap_values(model, test)
    plot_global_importance(shap_df)
    top3 = shap_df.abs().mean().sort_values(ascending=False).index[:3]
    logger.info("Most important features on test: %s", ", ".join(top3))

    scores = model.predict_proba(test[FEATURES])[:, 1]
    frauds = test[test[TARGET] == 1]
    idx = frauds.index[np.argmax(scores[test[TARGET] == 1])]
    row = test.loc[[idx]]
    print(f"\nWhy transaction {idx} got fraud score {scores[test.index.get_loc(idx)]:.3f}:")
    for r in explain_one(model, row):
        print(f"  {r['feature']:>6} = {r['value']:8.2f}  ->  {r['impact']:+.2f} {r['direction']}")
    logger.info("Saved %s", FIG_DIR / "shap_importance.png")


if __name__ == "__main__":
    main()
