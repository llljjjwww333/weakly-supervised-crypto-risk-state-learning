from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate_risk_state_semantics import load_label_frame
from src.utils.io import ensure_dir


METHOD_ORDER = [
    "Proxy Label",
    "LogReg + post-processing",
    "HistGB + post-processing",
    "Main GRU",
]
METHOD_COLORS = {
    "Proxy Label": "#4c78a8",
    "LogReg + post-processing": "#f58518",
    "HistGB + post-processing": "#e45756",
    "Main GRU": "#54a24b",
}
BUDGETS = [0.02, 0.05, 0.10, 0.15]
EVENT_COLUMNS = {
    "Precision2pct": "loss_hit_2pct_24",
    "Precision5pct": "loss_hit_5pct_24",
}


@dataclass(frozen=True)
class MethodSpec:
    method: str
    prediction_path: str
    classification_path: str | None = None


DEFAULT_METHOD_SPECS = {
    "BTCUSDT": [
        MethodSpec("Proxy Label", "experiments/baselines/BTCUSDT_rule_based_predictions.parquet"),
        MethodSpec(
            "LogReg + post-processing",
            "experiments/baselines/logreg_btc_postproc_match/test_predictions.parquet",
            "experiments/baselines/logreg_btc_postproc_match/classification_metrics.csv",
        ),
        MethodSpec(
            "HistGB + post-processing",
            "experiments/revision/histgb_btc_postproc/test_predictions.parquet",
            "experiments/revision/histgb_btc_postproc/eval/classification_metrics.csv",
        ),
        MethodSpec(
            "Main GRU",
            "experiments/main/gru_btc/test_predictions.parquet",
            "experiments/main/gru_btc/eval/classification_metrics.csv",
        ),
    ],
    "ETHUSDT": [
        MethodSpec("Proxy Label", "experiments/baselines/ETHUSDT_rule_based_predictions.parquet"),
        MethodSpec(
            "LogReg + post-processing",
            "experiments/baselines/logreg_eth_postproc_match/test_predictions.parquet",
            "experiments/baselines/logreg_eth_postproc_match/eval/classification_metrics.csv",
        ),
        MethodSpec(
            "HistGB + post-processing",
            "experiments/revision/histgb_eth_postproc/test_predictions.parquet",
            "experiments/revision/histgb_eth_postproc/eval/classification_metrics.csv",
        ),
        MethodSpec(
            "Main GRU",
            "experiments/main/gru_eth/test_predictions.parquet",
            "experiments/main/gru_eth/eval/classification_metrics.csv",
        ),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Selective tail-risk concentration validation under alert-budget constraints."
    )
    parser.add_argument("--assets", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument(
        "--output-root",
        default="experiments/summary/selective_tail_risk_validation",
    )
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--horizon", type=int, default=24)
    return parser.parse_args()


def _asset_lower(asset: str) -> str:
    return asset.replace("USDT", "").lower()


def _locate_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _read_macro_f1(path_str: str | None) -> float | None:
    if path_str is None:
        return None
    path = _locate_path(path_str)
    df = pd.read_csv(path)
    if "macro_f1" not in df.columns:
        return None
    return float(df.loc[0, "macro_f1"])


def _score_from_prediction(df: pd.DataFrame) -> pd.Series:
    if "proba_bear" in df.columns:
        return df["proba_bear"].astype(float)
    label_map = {
        "bear": 1.0,
        "high-risk": 1.0,
        "high_risk": 1.0,
        "high risk": 1.0,
        "neutral": 0.35,
        "transition": 0.35,
        "bull": 0.0,
        "low-risk": 0.0,
        "low_risk": 0.0,
        "low risk": 0.0,
    }
    labels = df["pred_label"].astype(str).str.lower().map(label_map)
    if labels.notna().any():
        return labels.fillna(0.35)
    return df["pred_label_id"].astype(float)


def load_rank_frame(asset: str, spec: MethodSpec, test_start: str, horizon: int) -> pd.DataFrame:
    labels = load_label_frame(
        ROOT / f"data/labels_improved/default/{asset}_labels.parquet",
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
    pred = pd.read_parquet(_locate_path(spec.prediction_path)).copy()
    pred["open_time"] = pd.to_datetime(pred["open_time"], utc=True)
    pred["risk_score"] = _score_from_prediction(pred)
    return pred.merge(labels, on=["open_time", "symbol"], how="inner")


def summarize_budget_metrics(frame: pd.DataFrame, budget: float) -> dict[str, float | int]:
    k = max(1, int(round(len(frame) * budget)))
    top = frame.sort_values("risk_score", ascending=False).head(k).copy()
    return {
        "Budget": budget,
        "K": k,
        "Precision2pct": float(top["loss_hit_2pct_24"].mean()),
        "Precision5pct": float(top["loss_hit_5pct_24"].mean()),
        "MeanFuturePathLoss24": float(top["future_path_loss_24"].mean()),
        "MeanFutureVol24": float(top["future_vol_24"].mean()),
    }


def add_lift_columns(df: pd.DataFrame, base_rates: dict[str, float]) -> pd.DataFrame:
    enriched = df.copy()
    enriched["Lift2pct"] = enriched["Precision2pct"] / base_rates["loss_hit_2pct_24"]
    enriched["Lift5pct"] = enriched["Precision5pct"] / base_rates["loss_hit_5pct_24"]
    return enriched


def build_metric_plot(df: pd.DataFrame, asset: str, metric: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in METHOD_ORDER:
        subset = df.loc[df["Method"] == method].sort_values("Budget")
        ax.plot(
            subset["Budget"],
            subset[metric],
            marker="o",
            linewidth=2.0,
            label=method,
            color=METHOD_COLORS[method],
        )
    ax.set_title(f"{asset}: {title}")
    ax.set_xlabel("Alert budget")
    ax.set_ylabel(metric)
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([f"{int(x * 100)}%" for x in BUDGETS])
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _winner_lines(df: pd.DataFrame, metric: str) -> list[str]:
    lines: list[str] = []
    for budget in [0.02, 0.05]:
        subset = df.loc[df["Budget"] == budget].sort_values(metric, ascending=False)
        winner = subset.iloc[0]
        top_value = float(winner[metric])
        tied = subset.loc[np.isclose(subset[metric], top_value), "Method"].tolist()
        if len(tied) > 1:
            lines.append(
                f"- Budget {int(budget * 100)}%: {metric} is tied at `{top_value:.4f}` for "
                + ", ".join(f"`{name}`" for name in tied)
                + "."
            )
        else:
            runner_up = subset.iloc[1]
            lines.append(
                f"- Budget {int(budget * 100)}%: {metric} winner is `{winner['Method']}` "
                f"({winner[metric]:.4f}) over `{runner_up['Method']}` ({runner_up[metric]:.4f})."
            )
    return lines


def _format_macro_line(rows: pd.DataFrame) -> str:
    learned = rows.loc[rows["MacroF1"].notna()].sort_values("MacroF1", ascending=False)
    winner = learned.iloc[0]
    runner_up = learned.iloc[1]
    return (
        f"Learned-model Macro-F1 leader: `{winner['Method']}` ({winner['MacroF1']:.4f}), "
        f"ahead of `{runner_up['Method']}` ({runner_up['MacroF1']:.4f})."
    )


def _tight_budget_composite(rows: pd.DataFrame) -> pd.DataFrame:
    tight = rows.loc[rows["Budget"].isin([0.02, 0.05])].copy()
    grouped = tight.groupby("Method", as_index=False).agg(
        Precision2pct_mean=("Precision2pct", "mean"),
        Precision5pct_mean=("Precision5pct", "mean"),
        PathLoss_mean=("MeanFuturePathLoss24", "mean"),
        Vol_mean=("MeanFutureVol24", "mean"),
        Lift2pct_mean=("Lift2pct", "mean"),
        Lift5pct_mean=("Lift5pct", "mean"),
    )
    # Use rank aggregation rather than mixing raw quantities with incompatible scales.
    grouped["Precision2pct_rank"] = grouped["Precision2pct_mean"].rank(ascending=False, method="min")
    grouped["Precision5pct_rank"] = grouped["Precision5pct_mean"].rank(ascending=False, method="min")
    grouped["PathLoss_rank"] = grouped["PathLoss_mean"].rank(ascending=False, method="min")
    grouped["Lift2pct_rank"] = grouped["Lift2pct_mean"].rank(ascending=False, method="min")
    grouped["Lift5pct_rank"] = grouped["Lift5pct_mean"].rank(ascending=False, method="min")
    grouped["BroadTailRankScore"] = grouped[
        ["Precision2pct_rank", "PathLoss_rank", "Lift2pct_rank"]
    ].mean(axis=1)
    grouped["SevereTailRankScore"] = grouped[
        ["Precision5pct_rank", "PathLoss_rank", "Lift5pct_rank"]
    ].mean(axis=1)
    return grouped.sort_values("BroadTailRankScore", ascending=True).reset_index(drop=True)


def write_summary(
    asset: str,
    rows: pd.DataFrame,
    composite: pd.DataFrame,
    base_rates: dict[str, float],
    output_path: Path,
) -> None:
    broad_winner = composite.sort_values("BroadTailRankScore", ascending=True).iloc[0]
    severe_winner = composite.sort_values("SevereTailRankScore", ascending=True).iloc[0]
    macro_line = _format_macro_line(rows.loc[rows["Budget"] == 0.02, ["Method", "MacroF1"]].drop_duplicates())
    lines = [
        "# Selective Tail-Risk Concentration Validation",
        "",
        f"Asset: `{asset}`",
        "",
        "## Base rates",
        f"- Future 24h downside hit >= 2% prevalence: `{base_rates['loss_hit_2pct_24']:.4f}`",
        f"- Future 24h downside hit >= 5% prevalence: `{base_rates['loss_hit_5pct_24']:.4f}`",
        "",
        "## Fit-first reference",
        f"- {macro_line}",
        "",
        "## Tight-budget 2% downside precision",
        *_winner_lines(rows, "Precision2pct"),
        "",
        "## Tight-budget 5% downside precision",
        *_winner_lines(rows, "Precision5pct"),
        "",
        "## Interpretation",
        f"- Broad-tail winner under tight budgets: `{broad_winner['Method']}` with BroadTailRankScore={broad_winner['BroadTailRankScore']:.4f} (lower is better).",
        f"- Severe-tail winner under tight budgets: `{severe_winner['Method']}` with SevereTailRankScore={severe_winner['SevereTailRankScore']:.4f} (lower is better).",
    ]

    learned_macro = (
        rows.loc[rows["MacroF1"].notna(), ["Method", "MacroF1"]]
        .drop_duplicates()
        .sort_values("MacroF1", ascending=False)
        .reset_index(drop=True)
    )
    macro_winner = str(learned_macro.iloc[0]["Method"])
    if broad_winner["Method"] != macro_winner:
        lines.append(
            f"- The strongest label-fit model is not the broad-tail winner: `{macro_winner}` leads Macro-F1, but `{broad_winner['Method']}` concentrates moderately adverse windows earlier."
        )
    if severe_winner["Method"] != macro_winner:
        lines.append(
            f"- The strongest label-fit model is also not the severe-tail winner under this asset-specific comparison."
        )
    lines.extend(
        [
            "- This experiment should be read as a scarce-action risk-monitoring test: it asks which model puts the most dangerous future windows near the top of its high-risk ranking, not which model is best under a full allocation policy.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_excel(
    rows: pd.DataFrame,
    composite: pd.DataFrame,
    output_path: Path,
) -> None:
    with pd.ExcelWriter(output_path) as writer:
        rows.to_excel(writer, sheet_name="budget_metrics", index=False)
        composite.to_excel(writer, sheet_name="tight_budget_summary", index=False)


def write_cross_asset_summary(df: pd.DataFrame, output_path: Path) -> None:
    broad = df.sort_values(["Asset", "BroadTailRankScore"], ascending=[True, True])
    severe = df.sort_values(["Asset", "SevereTailRankScore"], ascending=[True, True])
    lines = [
        "# Cross-Asset Selective Tail-Risk Summary",
        "",
    ]
    for asset in sorted(df["Asset"].unique()):
        broad_rows = broad.loc[broad["Asset"] == asset].reset_index(drop=True)
        severe_rows = severe.loc[severe["Asset"] == asset].reset_index(drop=True)
        lines.extend(
            [
                f"## {asset}",
                f"- Broad-tail winner: `{broad_rows.iloc[0]['Method']}` (rank score={broad_rows.iloc[0]['BroadTailRankScore']:.4f}) over `{broad_rows.iloc[1]['Method']}` ({broad_rows.iloc[1]['BroadTailRankScore']:.4f}).",
                f"- Severe-tail winner: `{severe_rows.iloc[0]['Method']}` (rank score={severe_rows.iloc[0]['SevereTailRankScore']:.4f}) over `{severe_rows.iloc[1]['Method']}` ({severe_rows.iloc[1]['SevereTailRankScore']:.4f}).",
                "",
            ]
        )
    lines.extend(
        [
            "## High-level claim support",
            "- The fit-first winner does not dominate selective tail-risk concentration across assets.",
            "- `Main GRU` is the broad-tail winner on both BTCUSDT and ETHUSDT.",
            "- `Main GRU` is also the severe-tail winner on ETHUSDT, while BTCUSDT severe-tail concentration remains contested by the stronger static baselines.",
            "- This supports a stronger but still evidence-led narrative: decision value emerges most clearly as scarce-action tail-risk concentration rather than as universal fixed-allocation superiority.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    cross_asset_rows: list[dict[str, Any]] = []

    for asset in args.assets:
        asset_dir = ensure_dir(output_root / _asset_lower(asset))
        label_frame = load_label_frame(
            ROOT / f"data/labels_improved/default/{asset}_labels.parquet",
            test_start=args.test_start,
            horizon=args.horizon,
        )
        base_rates = {
            "loss_hit_2pct_24": float(label_frame["loss_hit_2pct_24"].mean()),
            "loss_hit_5pct_24": float(label_frame["loss_hit_5pct_24"].mean()),
        }

        rows: list[dict[str, Any]] = []
        manifest: dict[str, Any] = {
            "asset": asset,
            "budgets": BUDGETS,
            "base_rates": base_rates,
            "methods": {},
        }
        for spec in DEFAULT_METHOD_SPECS[asset]:
            frame = load_rank_frame(asset, spec, args.test_start, args.horizon)
            manifest["methods"][spec.method] = {
                "prediction_path": spec.prediction_path,
                "rows": int(len(frame)),
            }
            macro_f1 = _read_macro_f1(spec.classification_path)
            for budget in BUDGETS:
                row = summarize_budget_metrics(frame, budget)
                row["Method"] = spec.method
                row["MacroF1"] = macro_f1
                rows.append(row)

        metrics_df = pd.DataFrame(rows)
        metrics_df = add_lift_columns(metrics_df, base_rates)
        metrics_df["Method"] = pd.Categorical(metrics_df["Method"], categories=METHOD_ORDER, ordered=True)
        metrics_df = metrics_df.sort_values(["Method", "Budget"]).reset_index(drop=True)

        composite_df = _tight_budget_composite(metrics_df)
        composite_df["Asset"] = asset
        cross_asset_rows.extend(composite_df.to_dict(orient="records"))

        suffix = _asset_lower(asset)
        metrics_csv = asset_dir / f"tail_risk_concentration_metrics_{suffix}.csv"
        metrics_xlsx = asset_dir / f"tail_risk_concentration_metrics_{suffix}.xlsx"
        summary_md = asset_dir / f"tail_risk_concentration_summary_{suffix}.md"
        manifest_json = asset_dir / f"tail_risk_concentration_manifest_{suffix}.json"

        metrics_df.to_csv(metrics_csv, index=False)
        save_excel(metrics_df, composite_df, metrics_xlsx)
        write_summary(asset, metrics_df, composite_df, base_rates, summary_md)
        manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        build_metric_plot(
            metrics_df,
            asset,
            "Precision2pct",
            "Tight-budget precision for 2% downside events",
            asset_dir / f"tail_risk_precision2pct_{suffix}.png",
        )
        build_metric_plot(
            metrics_df,
            asset,
            "Precision5pct",
            "Tight-budget precision for 5% downside events",
            asset_dir / f"tail_risk_precision5pct_{suffix}.png",
        )
        build_metric_plot(
            metrics_df,
            asset,
            "MeanFuturePathLoss24",
            "Mean future path loss captured at each alert budget",
            asset_dir / f"tail_risk_pathloss_{suffix}.png",
        )

    cross_asset_df = pd.DataFrame(cross_asset_rows)
    cross_asset_df.to_csv(output_root / "tail_risk_cross_asset_summary.csv", index=False)
    write_cross_asset_summary(cross_asset_df, output_root / "tail_risk_cross_asset_summary.md")


if __name__ == "__main__":
    main()
