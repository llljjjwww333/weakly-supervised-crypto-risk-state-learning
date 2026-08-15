from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.models.main.train_main import evaluate_semantic_audit, load_semantic_label_frame, summarize_stability


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--label-path", required=True)
    return parser.parse_args()


def read_train_args(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def summarize_run(run_dir: Path, label_path: Path) -> dict[str, float | int | str]:
    pred_path = run_dir / "test_predictions.parquet"
    args_path = run_dir / "train_args.json"
    if not pred_path.exists() or not args_path.exists():
        raise FileNotFoundError(f"Missing prediction or argument file under {run_dir}")

    train_args = read_train_args(args_path)
    pred = pd.read_parquet(pred_path)
    y_true = pred["proxy_label_id"].astype(int).to_numpy()
    y_pred = pred["pred_label_id"].astype(int).to_numpy()
    bear_f1, neutral_f1, bull_f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    stability = summarize_stability(pred)
    semantic_labels = load_semantic_label_frame(
        label_path,
        start_time=pred["open_time"].min(),
        end_time=pred["open_time"].max(),
        horizon=24,
    )
    semantic = evaluate_semantic_audit(pred, semantic_labels, alpha=0.05)
    return {
        "family": run_dir.parent.name,
        "seed": int(train_args["seed"]),
        "model_type": train_args["model_type"],
        "hidden_dim": int(train_args["hidden_dim"]),
        "num_layers": int(train_args["num_layers"]),
        "transformer_heads": int(train_args.get("transformer_heads", 4)),
        "transformer_ff_dim": int(train_args.get("transformer_ff_dim", 256)),
        "patch_len": int(train_args.get("patch_len", 16)),
        "patch_stride": int(train_args.get("patch_stride", 8)),
        "balance_mode": train_args.get("balance_mode", ""),
        "ce_class_weight_mode": train_args.get("ce_class_weight_mode", ""),
        "best_epoch": int(train_args.get("best_epoch", -1)),
        "rows": int(len(pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "bear_f1": float(bear_f1),
        "neutral_f1": float(neutral_f1),
        "bull_f1": float(bull_f1),
        "transitions": int(stability["transitions"]),
        "daily_switch_rate": float(stability["daily_switch_rate"]),
        "avg_state_duration_bars": float(stability["avg_state_duration_bars"]),
        "semantic_checks": int(semantic["semantic_checks"]),
        "risk_order_rate": float(semantic["risk_order_rate"]),
        "significant_risk_layering_rate": float(semantic["significant_risk_layering_rate"]),
    }


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    label_path = Path(args.label_path)
    summary_dir = run_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_dir in sorted((run_root / "runs").glob("*/*")):
        if run_dir.is_dir() and (run_dir / "test_predictions.parquet").exists():
            rows.append(summarize_run(run_dir, label_path))
    if not rows:
        raise ValueError(f"No completed runs found under {run_root / 'runs'}")

    per_run = pd.DataFrame(rows).sort_values(["family", "seed"]).reset_index(drop=True)
    per_run.to_csv(summary_dir / "per_run_summary.csv", index=False)

    metric_cols = [
        "macro_f1",
        "balanced_accuracy",
        "bear_f1",
        "neutral_f1",
        "bull_f1",
        "transitions",
        "daily_switch_rate",
        "avg_state_duration_bars",
        "risk_order_rate",
        "significant_risk_layering_rate",
    ]
    grouped = (
        per_run.groupby("family", sort=True)
        .agg(
            runs=("seed", "count"),
            **{f"{col}_mean": (col, "mean") for col in metric_cols},
            **{f"{col}_std": (col, "std") for col in metric_cols},
        )
        .reset_index()
    )
    grouped.to_csv(summary_dir / "model_family_summary.csv", index=False)

    manifest = {
        "run_root": str(run_root),
        "label_path": str(label_path),
        "completed_runs": int(len(per_run)),
        "families": grouped["family"].tolist(),
        "outputs": [
            str(summary_dir / "per_run_summary.csv"),
            str(summary_dir / "model_family_summary.csv"),
        ],
    }
    with open(summary_dir / "manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    print(per_run.to_string(index=False))
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()

