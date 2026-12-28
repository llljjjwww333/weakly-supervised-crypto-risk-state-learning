from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
BUDGETS = [0.02, 0.05]
PERIODS = [
    ("2025-H1", "2025-01-01", "2025-07-01"),
    ("2025-H2", "2025-07-01", "2026-01-01"),
    ("2026-YTD", "2026-01-01", None),
]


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
        description="Subperiod robustness for selective tail-risk concentration."
    )
    parser.add_argument("--assets", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--output-root", default="experiments/summary/selective_tail_risk_validation")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--horizon", type=int, default=24)
    return parser.parse_args()


def asset_lower(asset: str) -> str:
    return asset.replace("USDT", "").lower()


def locate_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def read_macro_f1(path_str: str | None) -> float | None:
    if path_str is None:
        return None
    df = pd.read_csv(locate_path(path_str))
    return float(df.loc[0, "macro_f1"]) if "macro_f1" in df.columns else None


def score_from_prediction(df: pd.DataFrame) -> pd.Series:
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
    labels["open_time"] = pd.to_datetime(labels["open_time"], utc=True)
    pred = pd.read_parquet(locate_path(spec.prediction_path)).copy()
    pred["open_time"] = pd.to_datetime(pred["open_time"], utc=True)
    pred["risk_score"] = score_from_prediction(pred)
    return pred.merge(labels, on=["open_time", "symbol"], how="inner")


def slice_period(frame: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    start_ts = pd.Timestamp(start, tz="UTC")
    result = frame.loc[frame["open_time"] >= start_ts]
    if end is not None:
        result = result.loc[result["open_time"] < pd.Timestamp(end, tz="UTC")]
    return result.copy()


def summarize(frame: pd.DataFrame, budget: float) -> dict[str, float | int]:
    k = max(1, int(round(len(frame) * budget)))
    top = frame.sort_values("risk_score", ascending=False).head(k)
    return {
        "K": k,
        "Precision2pct": float(top["loss_hit_2pct_24"].mean()),
        "Precision5pct": float(top["loss_hit_5pct_24"].mean()),
        "MeanFuturePathLoss24": float(top["future_path_loss_24"].mean()),
        "MeanFutureVol24": float(top["future_vol_24"].mean()),
        "BaseRate2pct": float(frame["loss_hit_2pct_24"].mean()),
        "BaseRate5pct": float(frame["loss_hit_5pct_24"].mean()),
    }


def write_summary(asset: str, rows: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Subperiod Robustness for Selective Tail-Risk Concentration",
        "",
        f"Asset: `{asset}`",
        "",
    ]
    for period in rows["Period"].drop_duplicates():
        lines.append(f"## {period}")
        subset = rows.loc[rows["Period"] == period]
        for budget in BUDGETS:
            budget_rows = subset.loc[subset["Budget"] == budget]
            for metric in ["Precision2pct", "Precision5pct", "MeanFuturePathLoss24"]:
                ranked = budget_rows.sort_values(metric, ascending=False).reset_index(drop=True)
                lines.append(
                    f"- Budget {int(budget * 100)}%, {metric}: winner `{ranked.loc[0, 'Method']}` "
                    f"({ranked.loc[0, metric]:.4f}) over `{ranked.loc[1, 'Method']}` ({ranked.loc[1, metric]:.4f})."
                )
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    cross_rows: list[dict[str, Any]] = []

    for asset in args.assets:
        asset_rows: list[dict[str, Any]] = []
        for spec in DEFAULT_METHOD_SPECS[asset]:
            frame = load_rank_frame(asset, spec, args.test_start, args.horizon)
            macro_f1 = read_macro_f1(spec.classification_path)
            for period_name, start, end in PERIODS:
                period_frame = slice_period(frame, start, end)
                if period_frame.empty:
                    continue
                for budget in BUDGETS:
                    row = {
                        "Asset": asset,
                        "Period": period_name,
                        "Budget": budget,
                        "Method": spec.method,
                        "MacroF1": macro_f1,
                        "Rows": len(period_frame),
                        **summarize(period_frame, budget),
                    }
                    asset_rows.append(row)
                    cross_rows.append(row)

        asset_df = pd.DataFrame(asset_rows)
        suffix = asset_lower(asset)
        out_dir = ensure_dir(output_root / suffix)
        asset_df.to_csv(out_dir / f"tail_risk_period_robustness_{suffix}.csv", index=False)
        with pd.ExcelWriter(out_dir / f"tail_risk_period_robustness_{suffix}.xlsx") as writer:
            asset_df.to_excel(writer, sheet_name="period_metrics", index=False)
        write_summary(asset, asset_df, out_dir / f"tail_risk_period_robustness_summary_{suffix}.md")

    pd.DataFrame(cross_rows).to_csv(output_root / "tail_risk_period_robustness_cross_asset.csv", index=False)


if __name__ == "__main__":
    main()
