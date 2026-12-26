"""Check whether new transactions still look like the data the model was trained on.

A model only works well on data similar to its training data. If customers start
behaving differently (new shops, new amounts, new fraud tricks), the inputs "drift"
and the model quietly gets worse. Banks watch for this every day.

We use the Population Stability Index (PSI) per feature:
    PSI < 0.10        stable
    0.10 to 0.25      moderate shift, keep an eye on it
    > 0.25            big shift, investigate and probably retrain

Run:  fraud-drift
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraud_detection.config import PROJECT_ROOT  # noqa: E402
from fraud_detection.data.validate import FEATURES  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
STABLE, MODERATE = 0.10, 0.25
# Time only counts up (seconds since the first transaction), so it always "drifts".
# That is expected, not a warning sign, so we leave it out of the check.
MONITORED = [f for f in FEATURES if f != "Time"]

log = logging.getLogger(__name__)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a reference sample and a new sample.

    Bins are the deciles of the reference data, so each bin holds about 10% of it.
    PSI adds up, over the bins, (new% - ref%) * ln(new% / ref%).
    """
    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("PSI needs at least one value in both samples")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        # Constant reference: use the bins below / equal / above that one value.
        edges = np.array([-np.inf, edges[0], np.nextafter(edges[0], np.inf), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(expected, edges)[0] / len(expected)
    new = np.histogram(actual, edges)[0] / len(actual)
    ref, new = np.clip(ref, 1e-6, None), np.clip(new, 1e-6, None)  # avoid log(0)
    return float(np.sum((new - ref) * np.log(new / ref)))


def status(value: float) -> str:
    if value < STABLE:
        return "stable"
    return "moderate" if value < MODERATE else "high"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI and status for every model feature, biggest shift first."""
    rows = [
        {"feature": f, "psi": psi(reference[f].to_numpy(), current[f].to_numpy())}
        for f in MONITORED
    ]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    out["status"] = out["psi"].map(status)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    results = {}
    for name in ["val", "test"]:
        report = drift_report(train, pd.read_parquet(DATA_DIR / f"{name}.parquet"))
        results[name] = report
        counts = report["status"].value_counts().to_dict()
        log.info("train -> %s: %s", name, counts)
        print(f"\nTop 5 shifted features, train -> {name}:")
        print(report.head(5).round(3).to_string(index=False))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {name: r.round(4).to_dict(orient="records") for name, r in results.items()}
    (REPORT_DIR / "drift_report.json").write_text(json.dumps(summary, indent=2))

    test = results["test"].sort_values("psi")
    colors = test["status"].map({"stable": "#4C9F70", "moderate": "#E0A030", "high": "#D1495B"})
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(test["feature"], test["psi"], color=colors)
    ax.axvline(STABLE, color="grey", linestyle="--", linewidth=1)
    ax.axvline(MODERATE, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("PSI (train vs test)")
    ax.set_title("Feature drift: training period vs test period")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "figures" / "drift_psi.png", dpi=120)
    log.info("Saved reports/drift_report.json and reports/figures/drift_psi.png")


if __name__ == "__main__":
    main()
