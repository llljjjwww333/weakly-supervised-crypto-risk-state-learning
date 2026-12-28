from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "experiments" / "summary" / "selective_tail_risk_validation"
FILTERING_OUTPUT_ROOT = ROOT / "experiments" / "summary" / "decision_level_validation"
RISK_OFF_OUTPUT_ROOT = ROOT / "experiments" / "summary" / "decision_risk_off_validation"
ALERT_OUTPUT_ROOT = ROOT / "experiments" / "summary" / "decision_alert_budget_validation"

METHOD_ORDER = [
    "Buy and Hold",
    "Proxy Label",
    "LogReg + post-processing",
    "HistGB + post-processing",
    "Main GRU",
]


REQUIRED_FILES = [
    OUTPUT_ROOT / "decision_validation_suite_manifest.json",
    OUTPUT_ROOT / "tail_risk_cross_asset_summary.csv",
    OUTPUT_ROOT / "tail_risk_cross_asset_summary.md",
    OUTPUT_ROOT / "tail_risk_period_robustness_cross_asset.csv",
    OUTPUT_ROOT / "tail_risk_bootstrap_cross_asset.csv",
    OUTPUT_ROOT / "tail_risk_bootstrap_cross_asset.md",
    OUTPUT_ROOT / "btc" / "tail_risk_concentration_summary_btc.md",
    OUTPUT_ROOT / "eth" / "tail_risk_concentration_summary_eth.md",
    OUTPUT_ROOT / "btc" / "tail_risk_precision2pct_btc.png",
    OUTPUT_ROOT / "btc" / "tail_risk_precision5pct_btc.png",
    OUTPUT_ROOT / "eth" / "tail_risk_precision2pct_eth.png",
    OUTPUT_ROOT / "eth" / "tail_risk_precision5pct_eth.png",
    OUTPUT_ROOT / "btc" / "tail_risk_period_robustness_summary_btc.md",
    OUTPUT_ROOT / "eth" / "tail_risk_period_robustness_summary_eth.md",
    OUTPUT_ROOT / "btc" / "tail_risk_bootstrap_summary_btc.md",
    OUTPUT_ROOT / "eth" / "tail_risk_bootstrap_summary_eth.md",
    FILTERING_OUTPUT_ROOT / "btc" / "state_filtering_metrics_btc.csv",
    FILTERING_OUTPUT_ROOT / "btc" / "state_filtering_metrics_btc.xlsx",
    FILTERING_OUTPUT_ROOT / "btc" / "decision_level_validation_summary_btc.md",
    FILTERING_OUTPUT_ROOT / "btc_neutral025" / "state_filtering_metrics_btc_neutral025.csv",
    FILTERING_OUTPUT_ROOT / "btc_neutral025" / "state_filtering_metrics_btc_neutral025.xlsx",
    FILTERING_OUTPUT_ROOT / "btc_neutral025" / "decision_level_validation_summary_btc_neutral025.md",
    FILTERING_OUTPUT_ROOT / "eth" / "state_filtering_metrics_eth.csv",
    FILTERING_OUTPUT_ROOT / "eth" / "state_filtering_metrics_eth.xlsx",
    FILTERING_OUTPUT_ROOT / "eth" / "decision_level_validation_summary_eth.md",
    FILTERING_OUTPUT_ROOT / "eth_neutral025" / "state_filtering_metrics_eth_neutral025.csv",
    FILTERING_OUTPUT_ROOT / "eth_neutral025" / "state_filtering_metrics_eth_neutral025.xlsx",
    FILTERING_OUTPUT_ROOT / "eth_neutral025" / "decision_level_validation_summary_eth_neutral025.md",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_event_metrics_btc.csv",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_event_metrics_btc.xlsx",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_strategy_metrics_btc.csv",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_strategy_metrics_btc.xlsx",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_equity_curve_btc.png",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_precision_2pct_btc.png",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_recall_2pct_btc.png",
    RISK_OFF_OUTPUT_ROOT / "btc" / "risk_off_summary_btc.md",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_event_metrics_eth.csv",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_event_metrics_eth.xlsx",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_strategy_metrics_eth.csv",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_strategy_metrics_eth.xlsx",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_equity_curve_eth.png",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_precision_2pct_eth.png",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_recall_2pct_eth.png",
    RISK_OFF_OUTPUT_ROOT / "eth" / "risk_off_summary_eth.md",
    ALERT_OUTPUT_ROOT / "btc" / "alert_budget_metrics_btc.csv",
    ALERT_OUTPUT_ROOT / "btc" / "alert_budget_metrics_btc.xlsx",
    ALERT_OUTPUT_ROOT / "btc" / "alert_budget_precision2pct_btc.png",
    ALERT_OUTPUT_ROOT / "btc" / "alert_budget_precision5pct_btc.png",
    ALERT_OUTPUT_ROOT / "btc" / "alert_budget_mean_path_loss_btc.png",
    ALERT_OUTPUT_ROOT / "btc" / "alert_budget_summary_btc.md",
    ALERT_OUTPUT_ROOT / "eth" / "alert_budget_metrics_eth.csv",
    ALERT_OUTPUT_ROOT / "eth" / "alert_budget_metrics_eth.xlsx",
    ALERT_OUTPUT_ROOT / "eth" / "alert_budget_precision2pct_eth.png",
    ALERT_OUTPUT_ROOT / "eth" / "alert_budget_precision5pct_eth.png",
    ALERT_OUTPUT_ROOT / "eth" / "alert_budget_mean_path_loss_eth.png",
    ALERT_OUTPUT_ROOT / "eth" / "alert_budget_summary_eth.md",
]


def fail(message: str) -> None:
    raise SystemExit(f"FAILED: {message}")


def require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        fail(f"{name} missing columns: {missing}")


def verify_required_files() -> None:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED_FILES if not path.exists()]
    if missing:
        fail("missing required output files: " + ", ".join(missing))


def verify_suite_manifest() -> None:
    manifest_path = OUTPUT_ROOT / "decision_validation_suite_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failed_steps = [step for step in manifest.get("steps", []) if step.get("returncode") != 0]
    if failed_steps:
        fail(f"suite manifest contains failed steps: {failed_steps}")
    missing_outputs = [item for item in manifest.get("outputs", []) if not item.get("exists")]
    if missing_outputs:
        fail(f"suite manifest contains missing outputs: {missing_outputs}")


def verify_rank_aggregation() -> None:
    path = OUTPUT_ROOT / "tail_risk_cross_asset_summary.csv"
    df = pd.read_csv(path)
    require_columns(
        df,
        [
            "Asset",
            "Method",
            "BroadTailRankScore",
            "SevereTailRankScore",
            "Precision2pct_rank",
            "Precision5pct_rank",
            "PathLoss_rank",
            "Lift2pct_rank",
            "Lift5pct_rank",
        ],
        path.name,
    )
    if {"BroadTailScore", "SevereTailScore"}.intersection(df.columns):
        fail("legacy raw-scale composite score columns are still present")
    for asset in ["BTCUSDT", "ETHUSDT"]:
        asset_rows = df.loc[df["Asset"] == asset]
        if asset_rows.empty:
            fail(f"missing asset in cross-asset summary: {asset}")
        if asset_rows["BroadTailRankScore"].isna().any():
            fail(f"NaN broad-tail rank score for {asset}")
        if asset_rows["SevereTailRankScore"].isna().any():
            fail(f"NaN severe-tail rank score for {asset}")


def verify_period_robustness() -> None:
    path = OUTPUT_ROOT / "tail_risk_period_robustness_cross_asset.csv"
    df = pd.read_csv(path)
    require_columns(
        df,
        [
            "Asset",
            "Period",
            "Budget",
            "Method",
            "Rows",
            "Precision2pct",
            "Precision5pct",
            "MeanFuturePathLoss24",
            "BaseRate2pct",
            "BaseRate5pct",
        ],
        path.name,
    )
    expected_periods = {"2025-H1", "2025-H2", "2026-YTD"}
    for asset in ["BTCUSDT", "ETHUSDT"]:
        periods = set(df.loc[df["Asset"] == asset, "Period"])
        if periods != expected_periods:
            fail(f"{asset} period coverage mismatch: {sorted(periods)}")
    if (df["Rows"] <= 0).any():
        fail("period robustness contains non-positive row counts")


def verify_bootstrap() -> None:
    path = OUTPUT_ROOT / "tail_risk_bootstrap_cross_asset.csv"
    df = pd.read_csv(path)
    require_columns(
        df,
        [
            "Asset",
            "Budget",
            "Metric",
            "Delta",
            "EmpiricalDelta",
            "CI_Low",
            "CI_High",
            "ProbPositive",
        ],
        path.name,
    )
    if not ((0.0 <= df["ProbPositive"]) & (df["ProbPositive"] <= 1.0)).all():
        fail("bootstrap probability outside [0, 1]")
    if (df["CI_Low"] > df["CI_High"]).any():
        fail("bootstrap confidence interval has low > high")
    required_metrics = {"Precision2pct", "Precision5pct", "MeanFuturePathLoss24"}
    if set(df["Metric"]) != required_metrics:
        fail(f"bootstrap metric coverage mismatch: {sorted(set(df['Metric']))}")

    summary = (OUTPUT_ROOT / "tail_risk_bootstrap_cross_asset.md").read_text(encoding="utf-8")
    for label in ["robust_positive", "directional_positive", "mixed"]:
        if label not in summary:
            fail(f"bootstrap summary missing support label documentation or result: {label}")


def verify_fixed_allocation() -> None:
    for asset in ["btc", "eth"]:
        for suffix in ["", "_neutral025"]:
            folder = f"{asset}{suffix}" if suffix else asset
            csv_name = f"state_filtering_metrics_{asset}{suffix}.csv"
            path = FILTERING_OUTPUT_ROOT / folder / csv_name
            df = pd.read_csv(path)
            require_columns(
                df,
                [
                    "Method",
                    "CumReturn",
                    "AnnReturn",
                    "Volatility",
                    "DownsideDeviation",
                    "Sharpe",
                    "MaxDD",
                    "Calmar",
                    "AvgExposure",
                    "Turnover",
                    "Switches",
                    "Rows",
                ],
                path.name,
            )
            if list(df["Method"]) != METHOD_ORDER:
                fail(f"{path.name} method order mismatch: {list(df['Method'])}")
            if df["Rows"].nunique() != 1:
                fail(f"{path.name} contains non-aligned row counts")
            buy_hold = df.loc[df["Method"] == "Buy and Hold"].iloc[0]
            if abs(float(buy_hold["AvgExposure"]) - 1.0) > 1e-12:
                fail(f"{path.name} Buy and Hold AvgExposure is not 1.0")


def verify_risk_off() -> None:
    for asset in ["btc", "eth"]:
        event_path = RISK_OFF_OUTPUT_ROOT / asset / f"risk_off_event_metrics_{asset}.csv"
        event_df = pd.read_csv(event_path)
        require_columns(
            event_df,
            [
                "Method",
                "Event",
                "Precision",
                "Recall",
                "Specificity",
                "FalseAlarmRate",
                "RiskOffRate",
            ],
            event_path.name,
        )
        if set(event_df["Method"]) != set(METHOD_ORDER):
            fail(f"{event_path.name} method coverage mismatch")
        for column in ["Precision", "Recall", "Specificity", "FalseAlarmRate", "RiskOffRate"]:
            values = event_df[column].fillna(0.0)
            if not ((0.0 <= values) & (values <= 1.0)).all():
                fail(f"{event_path.name} {column} outside [0, 1]")

        strategy_path = RISK_OFF_OUTPUT_ROOT / asset / f"risk_off_strategy_metrics_{asset}.csv"
        strategy_df = pd.read_csv(strategy_path)
        require_columns(
            strategy_df,
            ["Method", "CumReturn", "AnnReturn", "Volatility", "Sharpe", "MaxDD", "AvgExposure", "Turnover"],
            strategy_path.name,
        )
        if list(strategy_df["Method"]) != METHOD_ORDER:
            fail(f"{strategy_path.name} method order mismatch")


def verify_alert_budget() -> None:
    expected_budgets = {0.02, 0.05, 0.10, 0.15}
    for asset in ["btc", "eth"]:
        path = ALERT_OUTPUT_ROOT / asset / f"alert_budget_metrics_{asset}.csv"
        df = pd.read_csv(path)
        require_columns(
            df,
            [
                "Budget",
                "K",
                "Method",
                "Precision2pct",
                "Precision5pct",
                "MeanFuturePathLoss24",
                "BearPredRateInTopK",
            ],
            path.name,
        )
        if set(df["Method"]) != {"HistGB + post-processing", "Main GRU"}:
            fail(f"{path.name} method coverage mismatch")
        if set(round(float(item), 2) for item in df["Budget"]) != expected_budgets:
            fail(f"{path.name} budget coverage mismatch")
        for column in ["Precision2pct", "Precision5pct", "BearPredRateInTopK"]:
            if not ((0.0 <= df[column]) & (df[column] <= 1.0)).all():
                fail(f"{path.name} {column} outside [0, 1]")
        if (df["K"] <= 0).any():
            fail(f"{path.name} contains non-positive alert counts")


def main() -> None:
    verify_required_files()
    verify_suite_manifest()
    verify_rank_aggregation()
    verify_period_robustness()
    verify_bootstrap()
    verify_fixed_allocation()
    verify_risk_off()
    verify_alert_budget()
    print("Decision validation outputs verified.")


if __name__ == "__main__":
    main()
