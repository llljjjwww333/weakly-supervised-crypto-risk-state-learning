from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate_risk_state_semantics import load_label_frame
from src.utils.io import ensure_dir


ANNUALIZATION_DEFAULT = 24 * 365
METHOD_ORDER = [
    "Buy and Hold",
    "Proxy Label",
    "LogReg + post-processing",
    "HistGB + post-processing",
    "Main GRU",
]
METHOD_COLORS = {
    "Buy and Hold": "#7f7f7f",
    "Proxy Label": "#4c78a8",
    "LogReg + post-processing": "#f58518",
    "HistGB + post-processing": "#e45756",
    "Main GRU": "#54a24b",
}
STATE_ALIAS_MAP = {
    "bear": "bear",
    "high-risk": "bear",
    "high_risk": "bear",
    "high risk": "bear",
    "0": "bear",
    "neutral": "neutral",
    "transition": "neutral",
    "transitional": "neutral",
    "1": "neutral",
    "bull": "bull",
    "low-risk": "bull",
    "low_risk": "bull",
    "low risk": "bull",
    "2": "bull",
}


@dataclass(frozen=True)
class MethodSpec:
    method: str
    prediction_path: str | None
    classification_path: str | None = None


DEFAULT_METHOD_SPECS = {
    "BTCUSDT": [
        MethodSpec("Buy and Hold", None),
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
        MethodSpec("Buy and Hold", None),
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
        description="Binary risk-off validation for decision-level value of high-risk state semantics."
    )
    parser.add_argument("--assets", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--output-root", default="experiments/summary/decision_risk_off_validation")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--annualization", type=float, default=ANNUALIZATION_DEFAULT)
    return parser.parse_args()


def _asset_lower(asset: str) -> str:
    return asset.replace("USDT", "").lower()


def _normalize_state(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower().replace("_", "-")
    text = " ".join(text.split()).replace(" ", "-")
    return STATE_ALIAS_MAP.get(text)


def _read_classification_macro(path: str | None) -> float | None:
    if not path or not Path(path).exists():
        return None
    row = pd.read_csv(path).iloc[0]
    value = row.get("macro_f1")
    if pd.isna(value):
        return None
    return float(value)


def _locate_path(base_path: str | None, asset: str, required: bool) -> Path | None:
    if base_path is None:
        return None
    candidate = Path(base_path)
    if candidate.exists():
        return candidate
    if "histgb" in candidate.name.lower() and "postproc" in str(candidate).lower():
        token = _asset_lower(asset)
        pattern = f"*histgb*{token}*postproc*test_predictions.parquet"
        matches = sorted(Path("experiments").rglob(pattern))
        if matches:
            return matches[-1]
    if required:
        raise FileNotFoundError(f"Required file not found: {base_path}")
    return None


def load_prediction_frame(path: Path) -> pd.DataFrame:
    cols = ["open_time", "symbol", "pred_label", "pred_label_id", "proxy_label", "proxy_label_id"]
    df = pd.read_parquet(path)
    keep = [c for c in cols if c in df.columns]
    out = df[keep].copy()
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True)
    if "pred_label" not in out.columns and "proxy_label" in out.columns:
        out["pred_label"] = out["proxy_label"]
    if "pred_label_id" not in out.columns and "proxy_label_id" in out.columns:
        out["pred_label_id"] = out["proxy_label_id"]
    return out


def resolve_canonical_states(pred_df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
    normalized = pred_df.get("pred_label", pd.Series(index=pred_df.index, dtype=object)).map(_normalize_state)
    if normalized.notna().all() and not normalized.empty:
        return normalized, {"resolution": "pred_label_direct"}
    if "pred_label_id" in pred_df.columns:
        unique_ids = sorted(x for x in pred_df["pred_label_id"].dropna().unique())
        if unique_ids == [0, 1, 2]:
            mapped = pred_df["pred_label_id"].map({0: "bear", 1: "neutral", 2: "bull"})
            return mapped, {"resolution": "pred_label_id_direct_012"}
    if "proxy_label" in pred_df.columns:
        mapped = pred_df["proxy_label"].map(_normalize_state)
        if mapped.notna().all():
            return mapped, {"resolution": "proxy_label_fallback"}
    raise ValueError("Unable to resolve canonical states for prediction frame.")


def binary_confusion(y_true: pd.Series, y_pred: pd.Series) -> dict[str, int]:
    true = y_true.astype(int)
    pred = y_pred.astype(int)
    tp = int(((true == 1) & (pred == 1)).sum())
    tn = int(((true == 0) & (pred == 0)).sum())
    fp = int(((true == 0) & (pred == 1)).sum())
    fn = int(((true == 1) & (pred == 0)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def binary_metrics(conf: dict[str, int]) -> dict[str, float]:
    tp = conf["tp"]
    tn = conf["tn"]
    fp = conf["fp"]
    fn = conf["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    balanced_accuracy = (recall + specificity) / 2.0
    false_alarm_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1": f1,
        "BalancedAccuracy": balanced_accuracy,
        "FalseAlarmRate": false_alarm_rate,
    }


def compute_binary_strategy(frame: pd.DataFrame, annualization: float) -> dict[str, float]:
    out = frame.sort_values(["symbol", "open_time"]).copy()
    out["position"] = 1.0 - out["risk_off_signal"].astype(float)
    out = out.dropna(subset=["asset_return_t1"]).reset_index(drop=True)
    out["strategy_return"] = out["position"] * out["asset_return_t1"]
    out["equity"] = (1.0 + out["strategy_return"]).cumprod()
    out["running_max"] = out["equity"].cummax()
    out["drawdown"] = 1.0 - out["equity"] / out["running_max"]
    out["turnover_step"] = out["position"].diff().fillna(0.0).abs()
    mean_ret = float(out["strategy_return"].mean()) if not out.empty else 0.0
    vol = float(out["strategy_return"].std(ddof=0) * np.sqrt(annualization)) if not out.empty else 0.0
    ann_ret = mean_ret * annualization
    sharpe = ann_ret / vol if vol else 0.0
    maxdd = float(out["drawdown"].max()) if not out.empty else 0.0
    return {
        "CumReturn": float(out["equity"].iloc[-1] - 1.0) if not out.empty else 0.0,
        "AnnReturn": ann_ret,
        "Volatility": vol,
        "Sharpe": sharpe,
        "MaxDD": maxdd,
        "AvgExposure": float(out["position"].mean()) if not out.empty else 0.0,
        "Turnover": float(out["turnover_step"].mean()) if not out.empty else 0.0,
    }


def plot_binary_metric_bars(df: pd.DataFrame, metric: str, title: str, output_path: Path) -> None:
    ordered = df.copy()
    ordered["Method"] = pd.Categorical(ordered["Method"], categories=METHOD_ORDER, ordered=True)
    ordered = ordered.sort_values("Method")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        ordered["Method"],
        ordered[metric],
        color=[METHOD_COLORS.get(m, "#333333") for m in ordered["Method"]],
    )
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=20)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_binary_equity_curves(timeseries: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ordered_methods = [m for m in METHOD_ORDER if m in timeseries["Method"].unique()]
    for method in ordered_methods:
        subset = timeseries.loc[timeseries["Method"] == method]
        ax.plot(
            subset["open_time"],
            subset["equity"],
            label=method,
            color=METHOD_COLORS.get(method),
            linewidth=2.1 if method != "Buy and Hold" else 2.3,
        )
    ax.set_title("Binary Risk-Off Validation: Equity Curves")
    ax.set_xlabel("Time")
    ax.set_ylabel("Equity")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    all_claims: dict[str, Any] = {}

    for asset in args.assets:
        asset_dir = ensure_dir(output_root / _asset_lower(asset))
        label_path = Path(f"data/labels_improved/default/{asset}_labels.parquet")
        label_frame = load_label_frame(label_path, args.test_start, args.horizon)
        price = pd.read_parquet(f"data/interim/spot/1h/{asset}_clean.parquet", columns=["open_time", "close", "symbol"])
        price["open_time"] = pd.to_datetime(price["open_time"], utc=True)
        price = price.sort_values(["symbol", "open_time"]).reset_index(drop=True)
        price["asset_return_t1"] = price.groupby("symbol")["close"].shift(-1) / price["close"] - 1.0
        base = label_frame.merge(price[["open_time", "symbol", "asset_return_t1"]], on=["open_time", "symbol"], how="inner")

        event_defs = {
            "loss_hit_2pct_24": "Future 24h downside hit >= 2%",
            "loss_hit_5pct_24": "Future 24h downside hit >= 5%",
        }
        event_rows: list[dict[str, Any]] = []
        strategy_rows: list[dict[str, Any]] = []
        ts_frames: list[pd.DataFrame] = []
        manifest: dict[str, Any] = {"asset": asset, "methods": {}}

        for spec in DEFAULT_METHOD_SPECS[asset]:
            if spec.method == "Buy and Hold":
                method_frame = base.copy()
                method_frame["canonical_state"] = "bull"
                method_frame["risk_off_signal"] = 0
                macro_f1 = None
                manifest["methods"][spec.method] = {"resolution": "constant_long"}
            else:
                pred_path = _locate_path(spec.prediction_path, asset, required=True)
                pred_df = load_prediction_frame(pred_path)
                states, method_manifest = resolve_canonical_states(pred_df)
                pred_df["canonical_state"] = states
                pred_df["risk_off_signal"] = (pred_df["canonical_state"] == "bear").astype(int)
                method_frame = base.merge(
                    pred_df[["open_time", "symbol", "canonical_state", "risk_off_signal"]],
                    on=["open_time", "symbol"],
                    how="inner",
                )
                macro_f1 = _read_classification_macro(spec.classification_path)
                manifest["methods"][spec.method] = method_manifest

            for event_col, event_name in event_defs.items():
                conf = binary_confusion(method_frame[event_col], method_frame["risk_off_signal"])
                row = {
                    "Method": spec.method,
                    "Event": event_name,
                    "MacroF1": macro_f1,
                    **conf,
                    **binary_metrics(conf),
                    "RiskOffRate": float(method_frame["risk_off_signal"].mean()),
                }
                event_rows.append(row)

            strategy = compute_binary_strategy(method_frame, args.annualization)
            strategy_rows.append({"Method": spec.method, "MacroF1": macro_f1, **strategy})

            strategy_ts = method_frame[["open_time", "symbol", "asset_return_t1", "risk_off_signal"]].copy()
            strategy_ts["position"] = 1.0 - strategy_ts["risk_off_signal"].astype(float)
            strategy_ts = strategy_ts.dropna(subset=["asset_return_t1"]).reset_index(drop=True)
            strategy_ts["strategy_return"] = strategy_ts["position"] * strategy_ts["asset_return_t1"]
            strategy_ts["equity"] = (1.0 + strategy_ts["strategy_return"]).cumprod()
            strategy_ts["Method"] = spec.method
            ts_frames.append(strategy_ts[["open_time", "Method", "equity", "strategy_return", "position"]])

        event_df = pd.DataFrame(event_rows)
        strategy_df = pd.DataFrame(strategy_rows)
        event_df["Method"] = pd.Categorical(event_df["Method"], categories=METHOD_ORDER, ordered=True)
        strategy_df["Method"] = pd.Categorical(strategy_df["Method"], categories=METHOD_ORDER, ordered=True)
        event_df = event_df.sort_values(["Event", "Method"]).reset_index(drop=True)
        strategy_df = strategy_df.sort_values("Method").reset_index(drop=True)
        timeseries_df = pd.concat(ts_frames, ignore_index=True)

        event_csv = asset_dir / f"risk_off_event_metrics_{_asset_lower(asset)}.csv"
        strategy_csv = asset_dir / f"risk_off_strategy_metrics_{_asset_lower(asset)}.csv"
        event_xlsx = asset_dir / f"risk_off_event_metrics_{_asset_lower(asset)}.xlsx"
        strategy_xlsx = asset_dir / f"risk_off_strategy_metrics_{_asset_lower(asset)}.xlsx"
        summary_md = asset_dir / f"risk_off_summary_{_asset_lower(asset)}.md"
        manifest_json = asset_dir / f"risk_off_manifest_{_asset_lower(asset)}.json"
        equity_png = asset_dir / f"risk_off_equity_curve_{_asset_lower(asset)}.png"
        precision_png = asset_dir / f"risk_off_precision_2pct_{_asset_lower(asset)}.png"
        recall_png = asset_dir / f"risk_off_recall_2pct_{_asset_lower(asset)}.png"

        event_df.to_csv(event_csv, index=False)
        strategy_df.to_csv(strategy_csv, index=False)
        with pd.ExcelWriter(event_xlsx) as writer:
            event_df.to_excel(writer, sheet_name="event_metrics", index=False)
        with pd.ExcelWriter(strategy_xlsx) as writer:
            strategy_df.to_excel(writer, sheet_name="strategy_metrics", index=False)
        manifest_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        plot_binary_equity_curves(timeseries_df, equity_png)
        plot_binary_metric_bars(
            event_df.loc[event_df["Event"] == event_defs["loss_hit_2pct_24"], ["Method", "Precision"]],
            "Precision",
            f"{asset}: risk-off precision for 2% downside events",
            precision_png,
        )
        plot_binary_metric_bars(
            event_df.loc[event_df["Event"] == event_defs["loss_hit_2pct_24"], ["Method", "Recall"]],
            "Recall",
            f"{asset}: risk-off recall for 2% downside events",
            recall_png,
        )

        def _winner(metric: str, direction: str) -> str:
            subset = strategy_df.set_index("Method")
            hist = subset.loc["HistGB + post-processing", metric]
            gru = subset.loc["Main GRU", metric]
            if direction == "max":
                return "Main GRU" if gru > hist else "HistGB + post-processing" if hist > gru else "tie"
            return "Main GRU" if gru < hist else "HistGB + post-processing" if hist < gru else "tie"

        event_2 = event_df.loc[event_df["Event"] == event_defs["loss_hit_2pct_24"]].set_index("Method")
        event_5 = event_df.loc[event_df["Event"] == event_defs["loss_hit_5pct_24"]].set_index("Method")
        hist2 = event_2.loc["HistGB + post-processing"]
        gru2 = event_2.loc["Main GRU"]
        hist5 = event_5.loc["HistGB + post-processing"]
        gru5 = event_5.loc["Main GRU"]

        claim_lines = [
            "# Binary Risk-Off Validation of High-Risk State Semantics",
            "",
            f"Asset: `{asset}`",
            "",
            "## Event-detection comparison",
            (
                f"For 2% downside events, HistGB vs GRU: Precision {hist2['Precision']:.4f} vs {gru2['Precision']:.4f}, "
                f"Recall {hist2['Recall']:.4f} vs {gru2['Recall']:.4f}, F1 {hist2['F1']:.4f} vs {gru2['F1']:.4f}, "
                f"BalancedAccuracy {hist2['BalancedAccuracy']:.4f} vs {gru2['BalancedAccuracy']:.4f}."
            ),
            (
                f"For 5% downside events, HistGB vs GRU: Precision {hist5['Precision']:.4f} vs {gru5['Precision']:.4f}, "
                f"Recall {hist5['Recall']:.4f} vs {gru5['Recall']:.4f}, F1 {hist5['F1']:.4f} vs {gru5['F1']:.4f}, "
                f"BalancedAccuracy {hist5['BalancedAccuracy']:.4f} vs {gru5['BalancedAccuracy']:.4f}."
            ),
            "",
            "## Binary risk-off strategy comparison",
            (
                f"Strategy metrics, HistGB vs GRU: MaxDD {strategy_df.set_index('Method').loc['HistGB + post-processing','MaxDD']:.4f} "
                f"vs {strategy_df.set_index('Method').loc['Main GRU','MaxDD']:.4f}, Volatility "
                f"{strategy_df.set_index('Method').loc['HistGB + post-processing','Volatility']:.4f} vs "
                f"{strategy_df.set_index('Method').loc['Main GRU','Volatility']:.4f}, Sharpe "
                f"{strategy_df.set_index('Method').loc['HistGB + post-processing','Sharpe']:.4f} vs "
                f"{strategy_df.set_index('Method').loc['Main GRU','Sharpe']:.4f}."
            ),
            "",
            "## Evidence-supported interpretation",
            (
                f"2% downside-event F1 winner: "
                f"{'Main GRU' if gru2['F1'] > hist2['F1'] else 'HistGB + post-processing' if hist2['F1'] > gru2['F1'] else 'tie'}."
            ),
            (
                f"5% downside-event F1 winner: "
                f"{'Main GRU' if gru5['F1'] > hist5['F1'] else 'HistGB + post-processing' if hist5['F1'] > gru5['F1'] else 'tie'}."
            ),
            f"Binary strategy MaxDD winner: {_winner('MaxDD', 'min')}.",
            f"Binary strategy Volatility winner: {_winner('Volatility', 'min')}.",
            f"Binary strategy Sharpe winner: {_winner('Sharpe', 'max')}.",
            "",
            (
                "Use this experiment only to claim decision-level value if the same model improves downside-event detection "
                "and binary risk-off performance in a consistent direction."
            ),
        ]
        summary_md.write_text("\n".join(claim_lines) + "\n", encoding="utf-8")
        all_claims[asset] = {
            "event_csv": str(event_csv),
            "strategy_csv": str(strategy_csv),
            "summary_md": str(summary_md),
        }
        print(f"[wrote] {asset_dir}")
        print(event_df.to_string(index=False))
        print(strategy_df.to_string(index=False))

    print(json.dumps(all_claims, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
