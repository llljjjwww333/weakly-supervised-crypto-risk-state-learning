from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate_risk_state_semantics import load_label_frame
from src.utils.io import ensure_dir


METHOD_ORDER = [
    "HistGB + post-processing",
    "Main GRU",
]
METHOD_COLORS = {
    "HistGB + post-processing": "#e45756",
    "Main GRU": "#54a24b",
}
BUDGETS = [0.02, 0.05, 0.10, 0.15]


@dataclass(frozen=True)
class RankSpec:
    method: str
    prediction_path: str


DEFAULT_SPECS = {
    "BTCUSDT": [
        RankSpec("HistGB + post-processing", "experiments/revision/histgb_btc_postproc/test_predictions.parquet"),
        RankSpec("Main GRU", "experiments/main/gru_btc/test_predictions.parquet"),
    ],
    "ETHUSDT": [
        RankSpec("HistGB + post-processing", "experiments/revision/histgb_eth_postproc/test_predictions.parquet"),
        RankSpec("Main GRU", "experiments/main/gru_eth/test_predictions.parquet"),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Alert-budget validation for high-risk ranking quality."
    )
    parser.add_argument("--assets", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--output-root", default="experiments/summary/decision_alert_budget_validation")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--horizon", type=int, default=24)
    return parser.parse_args()


def _asset_lower(asset: str) -> str:
    return asset.replace("USDT", "").lower()


def load_rank_frame(asset: str, pred_path: str, test_start: str, horizon: int) -> pd.DataFrame:
    labels = load_label_frame(
        f"data/labels_improved/default/{asset}_labels.parquet",
        test_start=test_start,
        horizon=horizon,
    )[
        [
            "open_time",
            "symbol",
            "loss_hit_2pct_24",
            "loss_hit_5pct_24",
            "future_path_loss_24",
            "future_vol_24",
        ]
    ].copy()
    pred = pd.read_parquet(pred_path)[["open_time", "symbol", "proba_bear", "pred_label"]].copy()
    pred["open_time"] = pd.to_datetime(pred["open_time"], utc=True)
    return pred.merge(labels, on=["open_time", "symbol"], how="inner")


def summarize_budget_metrics(frame: pd.DataFrame, budget: float) -> dict[str, float | int]:
    k = max(1, int(round(len(frame) * budget)))
    top = frame.sort_values("proba_bear", ascending=False).head(k).copy()
    return {
        "Budget": budget,
        "K": k,
        "Precision2pct": float(top["loss_hit_2pct_24"].mean()),
        "Precision5pct": float(top["loss_hit_5pct_24"].mean()),
        "MeanFuturePathLoss24": float(top["future_path_loss_24"].mean()),
        "MeanFutureVol24": float(top["future_vol_24"].mean()),
        "BearPredRateInTopK": float((top["pred_label"].astype(str).str.lower() == "bear").mean()),
    }


def build_plot(df: pd.DataFrame, asset: str, output_path: Path, metric: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in METHOD_ORDER:
        subset = df.loc[df["Method"] == method].sort_values("Budget")
        ax.plot(
            subset["Budget"],
            subset[metric],
            marker="o",
            linewidth=2.1,
            label=method,
            color=METHOD_COLORS[method],
        )
    ax.set_title(f"{asset}: {title}")
    ax.set_xlabel("Alert budget fraction")
    ax.set_ylabel(metric)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    summary_index: dict[str, str] = {}

    for asset in args.assets:
        out_dir = ensure_dir(output_root / _asset_lower(asset))
        rows: list[dict[str, float | int | str]] = []
        for spec in DEFAULT_SPECS[asset]:
            frame = load_rank_frame(asset, spec.prediction_path, args.test_start, args.horizon)
            for budget in BUDGETS:
                row = summarize_budget_metrics(frame, budget)
                row["Method"] = spec.method
                rows.append(row)
        result = pd.DataFrame(rows)
        result["Method"] = pd.Categorical(result["Method"], categories=METHOD_ORDER, ordered=True)
        result = result.sort_values(["Budget", "Method"]).reset_index(drop=True)

        csv_path = out_dir / f"alert_budget_metrics_{_asset_lower(asset)}.csv"
        xlsx_path = out_dir / f"alert_budget_metrics_{_asset_lower(asset)}.xlsx"
        precision2_path = out_dir / f"alert_budget_precision2pct_{_asset_lower(asset)}.png"
        precision5_path = out_dir / f"alert_budget_precision5pct_{_asset_lower(asset)}.png"
        loss_path = out_dir / f"alert_budget_mean_path_loss_{_asset_lower(asset)}.png"
        summary_path = out_dir / f"alert_budget_summary_{_asset_lower(asset)}.md"

        result.to_csv(csv_path, index=False)
        with pd.ExcelWriter(xlsx_path) as writer:
            result.to_excel(writer, sheet_name="budget_metrics", index=False)

        build_plot(result, asset, precision2_path, "Precision2pct", "precision at budget for 2% downside events")
        build_plot(result, asset, precision5_path, "Precision5pct", "precision at budget for 5% downside events")
        build_plot(result, asset, loss_path, "MeanFuturePathLoss24", "mean future 24h path loss in top-K alerts")

        btc_lines = [
            "# Alert-Budget Validation of High-Risk Ranking",
            "",
            f"Asset: `{asset}`",
            "",
            "## Evidence-supported claim",
            (
                "This validation asks whether a model's high-risk scores are more useful when only a limited number "
                "of alerts can be issued. That is closer to a practical decision-support task than forcing a full "
                "three-level allocation rule."
            ),
            "",
            "## Budget-by-budget comparison",
        ]
        for budget in BUDGETS:
            subset = result.loc[result["Budget"] == budget].set_index("Method")
            hist = subset.loc["HistGB + post-processing"]
            gru = subset.loc["Main GRU"]
            btc_lines.append(
                (
                    f"- Budget {budget:.0%}: 2% downside precision HistGB vs GRU = "
                    f"{hist['Precision2pct']:.4f} vs {gru['Precision2pct']:.4f}; "
                    f"5% downside precision = {hist['Precision5pct']:.4f} vs {gru['Precision5pct']:.4f}; "
                    f"mean future path loss = {hist['MeanFuturePathLoss24']:.4f} vs {gru['MeanFuturePathLoss24']:.4f}."
                )
            )
        btc_lines.extend(
            [
                "",
                "## Interpretation",
                (
                    "If GRU wins precision consistently at low alert budgets, the paper can honestly claim that "
                    "semantic quality adds value in high-confidence risk-off ranking, even if it does not dominate "
                    "full-coverage recall or a fixed-allocation strategy."
                ),
            ]
        )
        summary_path.write_text("\n".join(btc_lines) + "\n", encoding="utf-8")
        summary_index[asset] = str(summary_path)
        print(f"[wrote] {out_dir}")
        print(result.to_string(index=False))

    print(json.dumps(summary_index, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
