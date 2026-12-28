from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
BUDGETS = [0.02, 0.05]
METRICS = [
    "Precision2pct",
    "Precision5pct",
    "MeanFuturePathLoss24",
]
PAIR_COMPARISONS = [
    ("Main GRU", "HistGB + post-processing", "MainGRU_minus_HistGB"),
    ("Main GRU", "LogReg + post-processing", "MainGRU_minus_LogReg"),
    ("HistGB + post-processing", "LogReg + post-processing", "HistGB_minus_LogReg"),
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
        description="Paired block-bootstrap robustness for selective tail-risk concentration."
    )
    parser.add_argument("--assets", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--output-root", default="experiments/summary/selective_tail_risk_validation")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--block-size", type=int, default=24)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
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
    if "macro_f1" not in df.columns:
        return None
    return float(df.loc[0, "macro_f1"])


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


def load_aligned_scores(asset: str, test_start: str, horizon: int) -> tuple[pd.DataFrame, dict[str, Any]]:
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

    manifest: dict[str, Any] = {"asset": asset, "methods": {}}
    frame = labels.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    for spec in DEFAULT_METHOD_SPECS[asset]:
        pred = pd.read_parquet(locate_path(spec.prediction_path)).copy()
        pred["open_time"] = pd.to_datetime(pred["open_time"], utc=True)
        pred[f"score__{spec.method}"] = score_from_prediction(pred)
        frame = frame.merge(
            pred[["open_time", "symbol", f"score__{spec.method}"]],
            on=["open_time", "symbol"],
            how="inner",
        )
        manifest["methods"][spec.method] = {
            "prediction_path": spec.prediction_path,
            "macro_f1": read_macro_f1(spec.classification_path),
        }
    frame = frame.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    manifest["aligned_rows"] = int(len(frame))
    return frame, manifest


def budget_metrics(frame: pd.DataFrame, method: str, budget: float) -> dict[str, float]:
    k = max(1, int(round(len(frame) * budget)))
    score_col = f"score__{method}"
    top = frame.sort_values(score_col, ascending=False).head(k)
    return {
        "Precision2pct": float(top["loss_hit_2pct_24"].mean()),
        "Precision5pct": float(top["loss_hit_5pct_24"].mean()),
        "MeanFuturePathLoss24": float(top["future_path_loss_24"].mean()),
    }


def circular_block_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=n_blocks)
    blocks = [(start + np.arange(block_size)) % n for start in starts]
    return np.concatenate(blocks)[:n]


def bootstrap_asset(
    frame: pd.DataFrame,
    bootstrap_samples: int,
    block_size: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    empirical_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    for budget in BUDGETS:
        empirical_by_method: dict[str, dict[str, float]] = {}
        for method in METHOD_ORDER:
            metrics = budget_metrics(frame, method, budget)
            empirical_by_method[method] = metrics
            empirical_rows.append({"Budget": budget, "Method": method, **metrics})

        for sample_id in range(bootstrap_samples):
            sample = frame.iloc[circular_block_indices(len(frame), block_size, rng)].reset_index(drop=True)
            sample_metrics = {method: budget_metrics(sample, method, budget) for method in METHOD_ORDER}
            for metric in METRICS:
                winner = max(METHOD_ORDER, key=lambda name: sample_metrics[name][metric])
                boot_rows.append(
                    {
                        "Budget": budget,
                        "Metric": metric,
                        "Sample": sample_id,
                        "Winner": winner,
                        **{
                            label: sample_metrics[left][metric] - sample_metrics[right][metric]
                            for left, right, label in PAIR_COMPARISONS
                        },
                    }
                )

        boot = pd.DataFrame(boot_rows)
        for metric in METRICS:
            subset = boot.loc[(boot["Budget"] == budget) & (boot["Metric"] == metric)]
            for left, right, delta_col in PAIR_COMPARISONS:
                values = subset[delta_col].to_numpy()
                comparison_rows.append(
                    {
                        "Budget": budget,
                        "Metric": metric,
                        "Delta": delta_col,
                        "EmpiricalDelta": empirical_by_method[left][metric]
                        - empirical_by_method[right][metric],
                        "CI_Low": float(np.quantile(values, 0.025)),
                        "CI_High": float(np.quantile(values, 0.975)),
                        "ProbPositive": float(np.mean(values > 0)),
                    }
                )

    return pd.DataFrame(empirical_rows), pd.DataFrame(comparison_rows)


def write_summary(asset: str, comparisons: pd.DataFrame, output_path: Path) -> None:
    lines = [
        "# Bootstrap Robustness for Selective Tail-Risk Concentration",
        "",
        f"Asset: `{asset}`",
        "",
        "Paired circular block bootstrap is used so each resample preserves the same timestamps across methods.",
        "The comparison focuses on low alert budgets and reports whether the observed Main GRU advantage is stable under resampling.",
        "",
    ]
    for budget in BUDGETS:
        lines.append(f"## Budget {int(budget * 100)}%")
        subset = comparisons.loc[comparisons["Budget"] == budget]
        for _, row in subset.iterrows():
            lines.append(
                f"- {row['Metric']} / {row['Delta']}: empirical={row['EmpiricalDelta']:.4f}, "
                f"95% CI=[{row['CI_Low']:.4f}, {row['CI_High']:.4f}], "
                f"P(delta>0)={row['ProbPositive']:.3f}."
            )
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def classify_support(row: pd.Series) -> str:
    if row["CI_Low"] > 0:
        return "robust_positive"
    if row["ProbPositive"] >= 0.80:
        return "directional_positive"
    if row["CI_High"] < 0:
        return "robust_negative"
    if row["ProbPositive"] <= 0.20:
        return "directional_negative"
    return "mixed"


def write_cross_asset_summary(cross: pd.DataFrame, output_path: Path) -> None:
    scored = cross.copy()
    scored["Support"] = scored.apply(classify_support, axis=1)

    lines = [
        "# Cross-Asset Bootstrap Robustness Summary",
        "",
        "This file is generated by `experiments/state_tail_risk_bootstrap.py`.",
        "Use it to decide how strongly the manuscript can discuss selective tail-risk concentration.",
        "",
        "Support labels:",
        "- `robust_positive`: 95% block-bootstrap CI is fully above zero.",
        "- `directional_positive`: CI crosses zero, but P(delta > 0) is at least 0.80.",
        "- `mixed`: evidence is not strong enough for a positive or negative claim.",
        "- `directional_negative` / `robust_negative`: the comparison favors the right-hand method.",
        "",
    ]

    for asset in sorted(scored["Asset"].unique()):
        lines.append(f"## {asset}")
        asset_rows = scored.loc[scored["Asset"] == asset].sort_values(["Budget", "Metric", "Delta"])
        for _, row in asset_rows.iterrows():
            lines.append(
                f"- Budget {int(row['Budget'] * 100)}%, {row['Metric']}, {row['Delta']}: "
                f"{row['Support']} (empirical={row['EmpiricalDelta']:.4f}, "
                f"CI=[{row['CI_Low']:.4f}, {row['CI_High']:.4f}], "
                f"P(delta>0)={row['ProbPositive']:.3f})."
            )
        lines.append("")

    focus = scored.loc[
        (scored["Delta"] == "MainGRU_minus_HistGB")
        & (scored["Metric"].isin(["Precision2pct", "MeanFuturePathLoss24"]))
    ]
    positive_focus = focus["Support"].isin(["robust_positive", "directional_positive"]).sum()
    total_focus = len(focus)
    lines.extend(
        [
            "## Manuscript Guidance",
            f"- Main GRU versus HistGB has positive broad-tail support in {positive_focus}/{total_focus} low-budget asset-metric checks.",
            "- Use `robust_positive` rows for strong wording.",
            "- Use `directional_positive` rows for cautious wording.",
            "- Do not use `mixed` rows as primary evidence for a strong downstream claim.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    all_comparisons: list[pd.DataFrame] = []

    for asset in args.assets:
        frame, manifest = load_aligned_scores(asset, args.test_start, args.horizon)
        empirical, comparisons = bootstrap_asset(
            frame=frame,
            bootstrap_samples=args.bootstrap_samples,
            block_size=args.block_size,
            seed=args.seed,
        )
        suffix = asset_lower(asset)
        out_dir = ensure_dir(output_root / suffix)
        empirical.to_csv(out_dir / f"tail_risk_bootstrap_empirical_{suffix}.csv", index=False)
        comparisons.to_csv(out_dir / f"tail_risk_bootstrap_comparisons_{suffix}.csv", index=False)
        write_summary(asset, comparisons, out_dir / f"tail_risk_bootstrap_summary_{suffix}.md")
        manifest.update(
            {
                "bootstrap_samples": args.bootstrap_samples,
                "block_size": args.block_size,
                "seed": args.seed,
                "budgets": BUDGETS,
            }
        )
        (out_dir / f"tail_risk_bootstrap_manifest_{suffix}.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        comparisons = comparisons.copy()
        comparisons["Asset"] = asset
        all_comparisons.append(comparisons)

    cross = pd.concat(all_comparisons, ignore_index=True)
    cross.to_csv(output_root / "tail_risk_bootstrap_cross_asset.csv", index=False)
    write_cross_asset_summary(cross, output_root / "tail_risk_bootstrap_cross_asset.md")


if __name__ == "__main__":
    main()
