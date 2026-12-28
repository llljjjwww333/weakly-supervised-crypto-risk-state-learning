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

from src.utils.io import ensure_dir


ANNUALIZATION_DEFAULT = 24 * 365
RISK_FREE_RATE_DEFAULT = 0.0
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
STANDARD_STATES = ["bear", "neutral", "bull"]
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
POSITION_PRESETS = {
    "neutral050": {"bear": 0.0, "neutral": 0.5, "bull": 1.0},
    "neutral025": {"bear": 0.0, "neutral": 0.25, "bull": 1.0},
}


@dataclass(frozen=True)
class MethodSpec:
    method: str
    prediction_path: str | None
    classification_path: str | None = None
    stability_path: str | None = None


DEFAULT_METHOD_SPECS = {
    "BTCUSDT": [
        MethodSpec("Buy and Hold", None),
        MethodSpec("Proxy Label", "experiments/baselines/BTCUSDT_rule_based_predictions.parquet"),
        MethodSpec(
            "LogReg + post-processing",
            "experiments/baselines/logreg_btc_postproc_match/test_predictions.parquet",
            "experiments/baselines/logreg_btc_postproc_match/classification_metrics.csv",
            "experiments/baselines/logreg_btc_postproc_match/stability_metrics.csv",
        ),
        MethodSpec(
            "HistGB + post-processing",
            "experiments/revision/histgb_btc_postproc/test_predictions.parquet",
            "experiments/revision/histgb_btc_postproc/eval/classification_metrics.csv",
            "experiments/revision/histgb_btc_postproc/stability.csv",
        ),
        MethodSpec(
            "Main GRU",
            "experiments/main/gru_btc/test_predictions.parquet",
            "experiments/main/gru_btc/eval/classification_metrics.csv",
            "experiments/main/gru_btc/stability.csv",
        ),
    ],
    "ETHUSDT": [
        MethodSpec("Buy and Hold", None),
        MethodSpec("Proxy Label", "experiments/baselines/ETHUSDT_rule_based_predictions.parquet"),
        MethodSpec(
            "LogReg + post-processing",
            "experiments/baselines/logreg_eth_postproc_match/test_predictions.parquet",
            "experiments/baselines/logreg_eth_postproc_match/eval/classification_metrics.csv",
            "experiments/baselines/logreg_eth_postproc_match/stability.csv",
        ),
        MethodSpec(
            "HistGB + post-processing",
            "experiments/revision/histgb_eth_postproc/test_predictions.parquet",
            "experiments/revision/histgb_eth_postproc/eval/classification_metrics.csv",
            "experiments/revision/histgb_eth_postproc/stability.csv",
        ),
        MethodSpec(
            "Main GRU",
            "experiments/main/gru_eth/test_predictions.parquet",
            "experiments/main/gru_eth/eval/classification_metrics.csv",
            "experiments/main/gru_eth/stability.csv",
        ),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decision-Level Validation of Risk-State Semantics."
    )
    parser.add_argument("--assets", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument(
        "--mapping-presets",
        nargs="+",
        default=["neutral050", "neutral025"],
        choices=sorted(POSITION_PRESETS),
    )
    parser.add_argument(
        "--output-root",
        default="experiments/summary/decision_level_validation",
    )
    parser.add_argument("--annualization", type=float, default=ANNUALIZATION_DEFAULT)
    parser.add_argument("--risk-free-rate", type=float, default=RISK_FREE_RATE_DEFAULT)
    parser.add_argument("--frequency", default="1h")
    parser.add_argument("--test-start", default="2025-01-01")
    return parser.parse_args()


def _read_table(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path, columns=columns)
    if table_path.suffix.lower() == ".csv":
        return pd.read_csv(table_path, usecols=columns)
    raise ValueError(f"Unsupported file format: {table_path}")


def _normalize_state_label(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower().replace("_", "-")
    text = " ".join(text.split()).replace(" ", "-")
    return STATE_ALIAS_MAP.get(text)


def _asset_lower(asset: str) -> str:
    return asset.replace("USDT", "").lower()


def _output_suffix(mapping_name: str) -> str:
    return "" if mapping_name == "neutral050" else f"_{mapping_name}"


def _output_dir(root: Path, asset: str, mapping_name: str) -> Path:
    lower = _asset_lower(asset)
    dirname = lower if mapping_name == "neutral050" else f"{lower}_{mapping_name}"
    return ensure_dir(root / dirname)


def _output_name(stem: str, asset: str, mapping_name: str, extension: str) -> str:
    lower = _asset_lower(asset)
    suffix = _output_suffix(mapping_name)
    return f"{stem}_{lower}{suffix}.{extension}"


def _locate_path(base_path: str | None, asset: str, required: bool) -> Path | None:
    if base_path is None:
        return None
    candidate = Path(base_path)
    if candidate.exists():
        return candidate
    if "histgb" in candidate.name.lower() and "postproc" in str(candidate).lower():
        asset_token = _asset_lower(asset)
        pattern = f"*histgb*{asset_token}*postproc*test_predictions.parquet"
        matches = sorted(Path("experiments").rglob(pattern))
        if matches:
            return matches[-1]
    if required:
        raise FileNotFoundError(f"Required file not found: {base_path}")
    return None


def load_price_data(asset: str, frequency: str = "1h") -> pd.DataFrame:
    path = Path(f"data/interim/spot/{frequency}/{asset}_clean.parquet")
    df = _read_table(path, columns=["open_time", "close", "symbol"]).copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df = df.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    df["asset_return_t1"] = df.groupby("symbol")["close"].shift(-1) / df["close"] - 1.0
    return df


def load_label_data(asset: str, test_start: str) -> pd.DataFrame:
    path = Path(f"data/labels_improved/default/{asset}_labels.parquet")
    columns = ["open_time", "symbol", "proxy_label", "proxy_label_id", "future_vol_24"]
    df = _read_table(path, columns=columns).copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    start = pd.Timestamp(test_start, tz="UTC")
    df = df.loc[df["open_time"] >= start].sort_values(["symbol", "open_time"]).reset_index(drop=True)
    return df


def load_state_predictions(asset: str, source_name: str, prediction_path: str | Path) -> pd.DataFrame:
    columns = ["open_time", "symbol", "pred_label", "pred_label_id", "proxy_label", "proxy_label_id"]
    available = _read_table(prediction_path).copy()
    keep = [col for col in columns if col in available.columns]
    if "open_time" not in keep or "symbol" not in keep:
        raise ValueError(f"{source_name} is missing open_time/symbol columns: {prediction_path}")
    out = available[keep].copy()
    if "pred_label" not in out.columns and "proxy_label" in out.columns:
        out["pred_label"] = out["proxy_label"]
    if "pred_label_id" not in out.columns and "proxy_label_id" in out.columns:
        out["pred_label_id"] = out["proxy_label_id"]
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True)
    out = out.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    out["source_name"] = source_name
    out["asset"] = asset
    return out


def _resolve_id_mapping_from_labels(frame: pd.DataFrame) -> tuple[dict[Any, str], str]:
    if "pred_label_id" not in frame.columns:
        return {}, "no_pred_label_id"
    working = frame[["pred_label_id"]].copy()
    if "pred_label" in frame.columns:
        working["pred_label"] = frame["pred_label"].map(_normalize_state_label)
        grouped = (
            working.dropna(subset=["pred_label"])
            .groupby("pred_label_id")["pred_label"]
            .agg(lambda s: s.value_counts().idxmax())
        )
        if len(grouped) == working["pred_label_id"].dropna().nunique():
            return grouped.to_dict(), "pred_label_majority"
    if "proxy_label" in frame.columns:
        working["proxy_label"] = frame["proxy_label"].map(_normalize_state_label)
        grouped = (
            working.dropna(subset=["proxy_label"])
            .groupby("pred_label_id")["proxy_label"]
            .agg(lambda s: s.value_counts().idxmax())
        )
        if len(grouped) == working["pred_label_id"].dropna().nunique():
            return grouped.to_dict(), "proxy_label_majority"
    unique_ids = sorted(x for x in working["pred_label_id"].dropna().unique())
    if unique_ids == [0, 1, 2]:
        return {0: "bear", 1: "neutral", 2: "bull"}, "direct_012"
    return {}, "unresolved"


def _resolve_id_mapping_from_risk(
    frame: pd.DataFrame,
    label_frame: pd.DataFrame,
) -> tuple[dict[Any, str], str]:
    if "pred_label_id" not in frame.columns:
        return {}, "no_pred_label_id"
    merged = frame.merge(
        label_frame[["open_time", "symbol", "future_vol_24"]],
        on=["open_time", "symbol"],
        how="inner",
    )
    risk_summary = (
        merged.dropna(subset=["pred_label_id", "future_vol_24"])
        .groupby("pred_label_id", as_index=False)["future_vol_24"]
        .mean()
        .sort_values("future_vol_24", ascending=False)
        .reset_index(drop=True)
    )
    if len(risk_summary) != 3:
        return {}, "risk_ordering_failed"
    risk_summary["canonical_state"] = STANDARD_STATES
    mapping = dict(zip(risk_summary["pred_label_id"], risk_summary["canonical_state"]))
    return mapping, "future_vol_24_risk_ordering"


def _resolve_states(
    frame: pd.DataFrame,
    label_frame: pd.DataFrame,
) -> tuple[pd.Series, dict[str, Any]]:
    normalized = frame.get("pred_label", pd.Series(index=frame.index, dtype=object)).map(_normalize_state_label)
    if normalized.notna().all() and not normalized.empty:
        manifest = {
            "mapping_resolution": "pred_label_direct",
            "pred_label_to_state": {
                str(k): v
                for k, v in frame[["pred_label"]]
                .assign(canonical=normalized)
                .drop_duplicates()
                .dropna()
                .itertuples(index=False, name=None)
            },
        }
        return normalized, manifest

    id_mapping, resolution = _resolve_id_mapping_from_labels(frame)
    if not id_mapping:
        id_mapping, resolution = _resolve_id_mapping_from_risk(frame, label_frame)
    if not id_mapping:
        raise ValueError("Unable to infer state mapping from current prediction frame.")

    resolved = frame["pred_label_id"].map(id_mapping)
    missing_mask = resolved.isna() & normalized.notna()
    resolved.loc[missing_mask] = normalized.loc[missing_mask]
    if resolved.isna().any():
        raise ValueError("State mapping inference left unresolved labels.")
    manifest = {
        "mapping_resolution": resolution,
        "pred_label_id_to_state": {str(k): v for k, v in id_mapping.items()},
    }
    if "pred_label" in frame.columns:
        manifest["raw_pred_label_examples"] = (
            frame[["pred_label", "pred_label_id"]].drop_duplicates().head(10).to_dict(orient="records")
        )
    return resolved, manifest


def map_states_to_positions(
    frame: pd.DataFrame,
    mapping_name: str,
    label_frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if mapping_name not in POSITION_PRESETS:
        raise ValueError(f"Unsupported mapping preset: {mapping_name}")
    if label_frame is None:
        raise ValueError("label_frame is required for state mapping inference.")
    out = frame.copy()
    states, manifest = _resolve_states(out, label_frame)
    out["canonical_state"] = states
    out["position"] = out["canonical_state"].map(POSITION_PRESETS[mapping_name]).astype(float)
    manifest.update(
        {
            "mapping_name": mapping_name,
            "state_to_position": POSITION_PRESETS[mapping_name],
            "resolved_state_counts": out["canonical_state"].value_counts(dropna=False).to_dict(),
        }
    )
    return out, manifest


def compute_strategy_returns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values(["symbol", "open_time"]).reset_index(drop=True).copy()
    out = out.dropna(subset=["asset_return_t1"]).reset_index(drop=True)
    out["strategy_return"] = out["position"] * out["asset_return_t1"]
    out["equity"] = (1.0 + out["strategy_return"]).cumprod()
    out["running_max_equity"] = out["equity"].cummax()
    out["drawdown"] = 1.0 - out["equity"] / out["running_max_equity"]
    diff = out["position"].diff().fillna(0.0)
    out["turnover_step"] = diff.abs()
    out["switch_step"] = diff.ne(0.0).astype(int)
    if not out.empty:
        out.loc[out.index[0], "switch_step"] = 0
    return out


def compute_performance_metrics(
    frame: pd.DataFrame,
    annualization: float = ANNUALIZATION_DEFAULT,
    risk_free_rate: float = RISK_FREE_RATE_DEFAULT,
) -> dict[str, float | int]:
    returns = frame["strategy_return"].astype(float).to_numpy()
    mean_return = float(np.mean(returns)) if len(returns) else 0.0
    volatility = float(np.std(returns, ddof=0) * np.sqrt(annualization)) if len(returns) else 0.0
    downside = np.minimum(returns, 0.0)
    downside_deviation = (
        float(np.std(downside, ddof=0) * np.sqrt(annualization)) if len(returns) else 0.0
    )
    ann_return = mean_return * annualization
    sharpe = 0.0 if volatility == 0.0 else (ann_return - risk_free_rate) / volatility
    max_dd = float(frame["drawdown"].max()) if not frame.empty else 0.0
    calmar = 0.0 if max_dd == 0.0 else ann_return / max_dd
    return {
        "CumReturn": float(frame["equity"].iloc[-1] - 1.0) if not frame.empty else 0.0,
        "AnnReturn": ann_return,
        "Volatility": volatility,
        "DownsideDeviation": downside_deviation,
        "Sharpe": sharpe,
        "MaxDD": max_dd,
        "Calmar": calmar,
        "AvgExposure": float(frame["position"].mean()) if not frame.empty else 0.0,
        "Turnover": float(frame["turnover_step"].mean()) if not frame.empty else 0.0,
        "Switches": int(frame["switch_step"].sum()) if not frame.empty else 0,
    }


def plot_equity_curves(result_frame: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for method in METHOD_ORDER:
        method_frame = result_frame.loc[result_frame["Method"] == method]
        if method_frame.empty:
            continue
        ax.plot(
            method_frame["open_time"],
            method_frame["equity"],
            label=method,
            linewidth=2.1 if method != "Buy and Hold" else 2.3,
            color=METHOD_COLORS.get(method, None),
            alpha=0.95,
        )
    ax.set_title("Decision-Level Validation of Risk-State Semantics: Equity Curves")
    ax.set_xlabel("Time")
    ax.set_ylabel("Equity")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_drawdowns(result_frame: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for method in METHOD_ORDER:
        method_frame = result_frame.loc[result_frame["Method"] == method]
        if method_frame.empty:
            continue
        ax.plot(
            method_frame["open_time"],
            method_frame["drawdown"],
            label=method,
            linewidth=2.1 if method != "Buy and Hold" else 2.3,
            color=METHOD_COLORS.get(method, None),
            alpha=0.95,
        )
    ax.set_title("Decision-Level Validation of Risk-State Semantics: Drawdown Curves")
    ax.set_xlabel("Time")
    ax.set_ylabel("Drawdown")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_metric_bars(metrics_df: pd.DataFrame, output_path: Path) -> None:
    metric_specs = [
        ("MaxDD", "Max Drawdown", False),
        ("Volatility", "Annualized Volatility", False),
        ("Sharpe", "Sharpe Ratio", True),
        ("Turnover", "Turnover", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.flatten()
    ordered = metrics_df.set_index("Method").reindex(METHOD_ORDER).reset_index()
    for ax, (metric, title, higher_is_better) in zip(axes, metric_specs):
        values = ordered[metric]
        colors = [METHOD_COLORS.get(method, "#333333") for method in ordered["Method"]]
        ax.bar(ordered["Method"], values, color=colors, alpha=0.9)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=20)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        ax.grid(axis="y", alpha=0.25)
        if higher_is_better:
            best_idx = values.idxmax()
        else:
            best_idx = values.idxmin()
        ax.patches[int(best_idx)].set_edgecolor("black")
        ax.patches[int(best_idx)].set_linewidth(1.2)
    fig.suptitle("Decision-Level Validation of Risk-State Semantics: Metric Comparison", y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _safe_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)


def _load_macro_metrics(classification_path: str | None, stability_path: str | None) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {
        "macro_f1": None,
        "balanced_accuracy": None,
        "daily_switch_rate": None,
        "avg_state_duration_bars": None,
    }
    if classification_path and Path(classification_path).exists():
        row = pd.read_csv(classification_path).iloc[0]
        out["macro_f1"] = _safe_float(row.get("macro_f1"))
        out["balanced_accuracy"] = _safe_float(row.get("balanced_accuracy"))
    if stability_path and Path(stability_path).exists():
        row = pd.read_csv(stability_path).iloc[0]
        out["daily_switch_rate"] = _safe_float(row.get("daily_switch_rate"))
        out["avg_state_duration_bars"] = _safe_float(row.get("avg_state_duration_bars"))
    return out


def _format_metric_line(method: str, row: pd.Series) -> str:
    return (
        f"- {method}: MaxDD={row['MaxDD']:.4f}, Volatility={row['Volatility']:.4f}, "
        f"Sharpe={row['Sharpe']:.4f}, AvgExposure={row['AvgExposure']:.4f}, Turnover={row['Turnover']:.4f}"
    )


def _compare_histgb_vs_gru(metrics_df: pd.DataFrame) -> dict[str, Any]:
    by_method = metrics_df.set_index("Method")
    hist = by_method.loc["HistGB + post-processing"]
    gru = by_method.loc["Main GRU"]
    comparisons = {
        "MaxDD": "lower",
        "Volatility": "lower",
        "Sharpe": "higher",
        "AvgExposure": "lower",
        "Turnover": "lower",
    }
    hist_wins = 0
    gru_wins = 0
    for metric, direction in comparisons.items():
        if direction == "lower":
            if hist[metric] < gru[metric]:
                hist_wins += 1
            elif gru[metric] < hist[metric]:
                gru_wins += 1
        else:
            if hist[metric] > gru[metric]:
                hist_wins += 1
            elif gru[metric] > hist[metric]:
                gru_wins += 1
    core_hist = 0
    core_gru = 0
    for metric, direction in {"MaxDD": "lower", "Volatility": "lower", "Sharpe": "higher"}.items():
        if direction == "lower":
            if hist[metric] < gru[metric]:
                core_hist += 1
            elif gru[metric] < hist[metric]:
                core_gru += 1
        else:
            if hist[metric] > gru[metric]:
                core_hist += 1
            elif gru[metric] > hist[metric]:
                core_gru += 1
    return {
        "hist_wins": hist_wins,
        "gru_wins": gru_wins,
        "core_hist_wins": core_hist,
        "core_gru_wins": core_gru,
    }


def _build_summary_text(
    asset: str,
    mapping_name: str,
    metrics_df: pd.DataFrame,
    macro_info: dict[str, dict[str, float | int | None]],
    skipped_methods: list[str],
    comparison_flags: dict[str, bool | str],
) -> str:
    lines = [
        "# Decision-Level Validation of Risk-State Semantics",
        "",
        f"Asset: `{asset}`",
        f"Position mapping: `{mapping_name}`",
        "",
        "## Risk-control metric snapshot",
    ]
    ordered = metrics_df.set_index("Method").reindex([m for m in METHOD_ORDER if m in metrics_df["Method"].values])
    for method, row in ordered.iterrows():
        lines.append(_format_metric_line(method, row))

    histgb_macro = macro_info.get("HistGB + post-processing", {}).get("macro_f1")
    gru_macro = macro_info.get("Main GRU", {}).get("macro_f1")
    compare = _compare_histgb_vs_gru(metrics_df)
    mapping_flag = comparison_flags["mapping_flag"]

    lines.extend(
        [
            "",
            "## Q1",
            (
                f"`HistGB + post-processing` Macro-F1={histgb_macro:.4f} and `Main GRU` Macro-F1={gru_macro:.4f}. "
                f"On the decision-level risk-control metrics, HistGB wins {compare['hist_wins']} of 5 tracked comparisons, "
                f"while Main GRU wins {compare['gru_wins']} of 5."
            ),
        ]
    )
    if histgb_macro is not None and gru_macro is not None and histgb_macro > gru_macro and compare["core_gru_wins"] >= 2:
        lines.append(
            "Conclusion: classification advantage did not translate into better decision-level risk control."
        )
    else:
        better = "HistGB + post-processing" if compare["core_hist_wins"] > compare["core_gru_wins"] else "Main GRU"
        lines.append(f"Conclusion: {better} provides the stronger core risk-control profile under this mapping.")

    lines.extend(
        [
            "",
            "## Q2",
            (
                f"Across the core metrics (`MaxDD`, `Volatility`, `Sharpe`), "
                f"`Main GRU` wins {compare['core_gru_wins']} and `HistGB + post-processing` wins {compare['core_hist_wins']}."
            ),
            (
                "This is the direct decision-level check for whether stronger semantic layering aligns with lower drawdown, "
                "lower volatility, and more reasonable risk exposure."
            ),
            "",
            "## Q3",
        ]
    )
    if histgb_macro is not None and gru_macro is not None and histgb_macro > gru_macro and compare["core_gru_wins"] >= 2:
        lines.append(
            "Yes. The three-axis audit would flag a model with stronger classification fit but weaker decision-level risk value."
        )
    else:
        lines.append(
            "The three-axis audit remains useful, but the classification-versus-semantics reversal is weaker under this mapping."
        )

    lines.extend(
        [
            "",
            "## Mapping robustness",
            f"Result: `{mapping_flag}`.",
            (
                "Interpretation: use the neutral025 result only as sensitivity evidence if the two mappings disagree; "
                "otherwise the decision-level conclusion is mapping-robust."
            ),
        ]
    )

    if skipped_methods:
        lines.extend(["", "## Omitted methods"])
        for item in skipped_methods:
            lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def save_results(
    metrics_df: pd.DataFrame,
    output_dir: Path,
    asset: str,
    mapping_name: str,
    timeseries_df: pd.DataFrame | None = None,
    mapping_manifest: dict[str, Any] | None = None,
    summary_text: str | None = None,
) -> None:
    ensure_dir(output_dir)
    csv_path = output_dir / _output_name("state_filtering_metrics", asset, mapping_name, "csv")
    xlsx_path = output_dir / _output_name("state_filtering_metrics", asset, mapping_name, "xlsx")
    metrics_df.to_csv(csv_path, index=False)
    excel_timeseries = None
    if timeseries_df is not None:
        excel_timeseries = timeseries_df.copy()
        if "open_time" in excel_timeseries.columns:
            open_time = pd.to_datetime(excel_timeseries["open_time"], utc=True, errors="coerce")
            excel_timeseries["open_time"] = open_time.dt.tz_localize(None)
    with pd.ExcelWriter(xlsx_path) as writer:
        metrics_df.to_excel(writer, sheet_name="metrics", index=False)
        if excel_timeseries is None:
            pd.DataFrame().to_excel(writer, sheet_name="timeseries_summary", index=False)
        else:
            excel_timeseries.to_excel(writer, sheet_name="timeseries_summary", index=False)
    if summary_text is not None:
        summary_path = output_dir / _output_name("decision_level_validation_summary", asset, mapping_name, "md")
        summary_path.write_text(summary_text, encoding="utf-8")
    manifest_path = output_dir / _output_name("state_mapping_manifest", asset, mapping_name, "json")
    manifest_path.write_text(json.dumps(mapping_manifest or {}, ensure_ascii=False, indent=2), encoding="utf-8")


def _prepare_method_frame(
    asset: str,
    method_spec: MethodSpec,
    price_df: pd.DataFrame,
    label_df: pd.DataFrame,
    mapping_name: str,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, float | int | None]]:
    merged_base = price_df.merge(label_df, on=["open_time", "symbol"], how="inner")
    if method_spec.method == "Buy and Hold":
        method_frame = merged_base.copy()
        method_frame["position"] = 1.0
        method_frame["canonical_state"] = "bull"
        manifest = {
            "mapping_resolution": "buy_and_hold_constant",
            "mapping_name": mapping_name,
            "state_to_position": {"constant_long": 1.0},
        }
        return method_frame, manifest, {}

    if method_spec.prediction_path is None:
        raise ValueError(f"Prediction path is required for {method_spec.method}.")
    prediction_path = _locate_path(
        method_spec.prediction_path,
        asset,
        required=asset == "BTCUSDT" or method_spec.method != "HistGB + post-processing",
    )
    if prediction_path is None:
        raise FileNotFoundError(f"Prediction path missing for {method_spec.method}: {method_spec.prediction_path}")
    pred_df = load_state_predictions(asset, method_spec.method, prediction_path)
    method_frame = merged_base.merge(
        pred_df[["open_time", "symbol", "pred_label", "pred_label_id", "proxy_label", "proxy_label_id"]],
        on=["open_time", "symbol"],
        how="inner",
        suffixes=("", "_pred"),
    )
    mapped_frame, manifest = map_states_to_positions(method_frame, mapping_name, label_df)
    macro_info = _load_macro_metrics(method_spec.classification_path, method_spec.stability_path)
    return mapped_frame, manifest, macro_info


def _run_for_asset_and_mapping(
    asset: str,
    mapping_name: str,
    specs: list[MethodSpec],
    output_root: Path,
    annualization: float,
    risk_free_rate: float,
    test_start: str,
    frequency: str,
) -> dict[str, Any]:
    price_df = load_price_data(asset, frequency=frequency)
    label_df = load_label_data(asset, test_start=test_start)
    metrics_rows: list[dict[str, Any]] = []
    timeseries_frames: list[pd.DataFrame] = []
    manifest: dict[str, Any] = {"asset": asset, "mapping_name": mapping_name, "methods": {}}
    skipped_methods: list[str] = []
    macro_info: dict[str, dict[str, float | int | None]] = {}

    for spec in specs:
        try:
            method_frame, method_manifest, method_macro = _prepare_method_frame(
                asset=asset,
                method_spec=spec,
                price_df=price_df,
                label_df=label_df,
                mapping_name=mapping_name,
            )
        except FileNotFoundError as exc:
            if asset == "BTCUSDT":
                raise
            skipped_methods.append(f"{spec.method} omitted due to missing prediction file: {exc}")
            continue

        result_frame = compute_strategy_returns(method_frame)
        result_frame["Method"] = spec.method
        metrics = compute_performance_metrics(result_frame, annualization=annualization, risk_free_rate=risk_free_rate)
        metrics["Method"] = spec.method
        metrics["Rows"] = int(len(result_frame))
        metrics_rows.append(metrics)
        timeseries_frames.append(
            result_frame[
                [
                    "open_time",
                    "symbol",
                    "Method",
                    "position",
                    "canonical_state",
                    "asset_return_t1",
                    "strategy_return",
                    "equity",
                    "drawdown",
                ]
            ].copy()
        )
        manifest["methods"][spec.method] = method_manifest
        macro_info[spec.method] = method_macro

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df["Method"] = pd.Categorical(metrics_df["Method"], categories=METHOD_ORDER, ordered=True)
    metrics_df = metrics_df.sort_values("Method").reset_index(drop=True)
    timeseries_df = pd.concat(timeseries_frames, ignore_index=True)
    output_dir = _output_dir(output_root, asset, mapping_name)

    plot_equity_curves(
        timeseries_df,
        output_dir / _output_name("state_filtering_equity_curve", asset, mapping_name, "png"),
    )
    plot_drawdowns(
        timeseries_df,
        output_dir / _output_name("state_filtering_drawdown_curve", asset, mapping_name, "png"),
    )
    plot_metric_bars(
        metrics_df,
        output_dir / _output_name("state_filtering_metric_bars", asset, mapping_name, "png"),
    )

    return {
        "metrics_df": metrics_df,
        "timeseries_df": timeseries_df,
        "manifest": manifest,
        "macro_info": macro_info,
        "skipped_methods": skipped_methods,
        "output_dir": output_dir,
    }


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    per_asset_mapping: dict[str, dict[str, Any]] = {}

    for asset in args.assets:
        specs = DEFAULT_METHOD_SPECS.get(asset)
        if specs is None:
            raise ValueError(f"No default method spec configured for asset: {asset}")
        per_asset_mapping[asset] = {}
        for mapping_name in args.mapping_presets:
            per_asset_mapping[asset][mapping_name] = _run_for_asset_and_mapping(
                asset=asset,
                mapping_name=mapping_name,
                specs=specs,
                output_root=output_root,
                annualization=args.annualization,
                risk_free_rate=args.risk_free_rate,
                test_start=args.test_start,
                frequency=args.frequency,
            )

    for asset, mapping_results in per_asset_mapping.items():
        comparison_flags: dict[str, bool | str] = {}
        base_metrics = mapping_results["neutral050"]["metrics_df"]
        alt_metrics = mapping_results.get("neutral025", {}).get("metrics_df")
        if alt_metrics is None:
            comparison_flags["mapping_flag"] = "mapping-robust"
        else:
            base_compare = _compare_histgb_vs_gru(base_metrics)
            alt_compare = _compare_histgb_vs_gru(alt_metrics)
            same_core = (
                base_compare["core_gru_wins"] == alt_compare["core_gru_wins"]
                and base_compare["core_hist_wins"] == alt_compare["core_hist_wins"]
            )
            comparison_flags["mapping_flag"] = "mapping-robust" if same_core else "mapping-sensitive"

        for mapping_name, payload in mapping_results.items():
            summary_text = _build_summary_text(
                asset=asset,
                mapping_name=mapping_name,
                metrics_df=payload["metrics_df"],
                macro_info=payload["macro_info"],
                skipped_methods=payload["skipped_methods"],
                comparison_flags=comparison_flags,
            )
            save_results(
                metrics_df=payload["metrics_df"],
                output_dir=payload["output_dir"],
                asset=asset,
                mapping_name=mapping_name,
                timeseries_df=payload["timeseries_df"],
                mapping_manifest=payload["manifest"],
                summary_text=summary_text,
            )
            print(f"[wrote] {payload['output_dir']}")
            print(payload["metrics_df"].to_string(index=False))


if __name__ == "__main__":
    main()
