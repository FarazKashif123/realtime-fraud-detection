"""Exploratory data analysis on the TRAINING split only.

Looking at validation or test data while exploring would leak information
about the "future" into our decisions, so EDA uses train.parquet alone.
Charts are saved to reports/figures/ so they can be shown in the README.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from fraud_detection.config import PROJECT_ROOT  # noqa: E402
from fraud_detection.data.validate import PCA_FEATURES, TARGET  # noqa: E402

logger = logging.getLogger(__name__)
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
NORMAL, FRAUD = "#4C72B0", "#C44E52"


def class_balance(df: pd.DataFrame) -> None:
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Normal", "Fraud"], counts.values, color=[NORMAL, FRAUD])
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title(f"Class balance: {100 * df[TARGET].mean():.3f}% fraud")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_balance.png", dpi=120)
    plt.close(fig)


def fraud_rate_by_hour(df: pd.DataFrame) -> None:
    hour = (df["Time"] // 3600 % 24).astype(int)
    rate = df.groupby(hour)[TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(rate.index, rate.values, color=FRAUD)
    ax.set_xlabel("Hour of day (hours since first transaction, mod 24)")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate by hour: much higher at night")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fraud_rate_by_hour.png", dpi=120)
    plt.close(fig)


def amount_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = [0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 30000]
    for label, color, cls in [("Normal", NORMAL, 0), ("Fraud", FRAUD, 1)]:
        amounts = df.loc[df[TARGET] == cls, "Amount"].clip(upper=29999)
        share = pd.cut(amounts, bins, right=False).value_counts(normalize=True, sort=False)
        ax.plot(range(len(share)), share.values * 100, marker="o", color=color, label=label)
    ax.set_xticks(range(len(bins) - 1), [f"{b}+" for b in bins[:-1]], rotation=45)
    ax.set_xlabel("Amount")
    ax.set_ylabel("% of transactions")
    ax.set_title("Amount: fraud is often tiny test purchases")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "amount_distribution.png", dpi=120)
    plt.close(fig)


def top_feature_separation(df: pd.DataFrame, k: int = 6) -> list[str]:
    """Rank PCA features by how far apart the fraud and normal means are."""
    means = df.groupby(TARGET)[PCA_FEATURES].mean()
    gap = ((means.loc[1] - means.loc[0]).abs() / df[PCA_FEATURES].std()).sort_values(
        ascending=False
    )
    top = list(gap.index[:k])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.flat, top, strict=True):
        ax.hist(df.loc[df[TARGET] == 0, col], bins=60, density=True, alpha=0.6, color=NORMAL)
        ax.hist(df.loc[df[TARGET] == 1, col], bins=60, density=True, alpha=0.6, color=FRAUD)
        ax.set_title(col)
    fig.legend(["Normal", "Fraud"], loc="upper right")
    fig.suptitle("Most separating features: fraud sits far from normal")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "top_features.png", dpi=120)
    plt.close(fig)
    return top


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "train.parquet")
    class_balance(df)
    fraud_rate_by_hour(df)
    amount_distribution(df)
    top = top_feature_separation(df)
    med = df.groupby(TARGET)["Amount"].median()
    logger.info("Train rows: %d, fraud: %d", len(df), int(df[TARGET].sum()))
    logger.info("Median amount: normal %.2f, fraud %.2f", med[0], med[1])
    logger.info("Most separating features: %s", ", ".join(top))
    logger.info("Charts saved to %s", FIG_DIR)


if __name__ == "__main__":
    main()
