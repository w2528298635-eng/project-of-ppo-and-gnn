"""Render reproducible PPO and in-sample training-monitor curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _load_metrics(path: Path) -> pd.DataFrame:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not records:
        raise ValueError(f"no training metrics in {path}")
    frame = pd.DataFrame(records).sort_values("update")
    numeric = frame.select_dtypes(include="number")
    if not numeric.map(lambda value: pd.notna(value) or pd.isna(value)).all().all():
        raise ValueError("unparseable numeric training metrics")
    return frame


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    if path.stat().st_size == 0:
        raise RuntimeError(f"empty plot {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    frame = _load_metrics(results_dir / "training_metrics.jsonl")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for stage, group in frame.groupby("stage", sort=False):
        ax.plot(group["update"], group["mean_return"], alpha=0.28, label=f"{stage} raw")
    rolling = frame["mean_return"].rolling(25, min_periods=1).mean()
    ax.plot(frame["update"], rolling, color="black", linewidth=2, label="25-update mean")
    ax.set(xlabel="Global update", ylabel="Mean episode return", title="PPO training return")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    _save(fig, results_dir / "reward_curve.png")

    monitored = frame.dropna(subset=["training_total_tardiness"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(monitored["update"], monitored["training_total_tardiness"], marker="o")
    ax.plot(
        monitored["update"],
        monitored["training_total_tardiness"].cummin(),
        linewidth=2,
        label="best so far",
    )
    ax.set(
        xlabel="Global update",
        ylabel="Total tardiness",
        title="Deterministic in-sample training tardiness",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    _save(fig, results_dir / "training_tardiness.png")

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for ax, column, title in zip(
        axes,
        ("policy_loss", "value_loss", "entropy"),
        ("Policy loss", "Value loss", "Policy entropy"),
    ):
        ax.plot(frame["update"], frame[column], alpha=0.45)
        ax.plot(frame["update"], frame[column].rolling(25, min_periods=1).mean(), linewidth=2)
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Global update")
    fig.suptitle("PPO optimization diagnostics")
    _save(fig, results_dir / "loss_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
