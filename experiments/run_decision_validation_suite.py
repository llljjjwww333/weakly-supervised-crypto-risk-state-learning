from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "experiments" / "summary" / "selective_tail_risk_validation"
FILTERING_OUTPUT_ROOT = ROOT / "experiments" / "summary" / "decision_level_validation"
RISK_OFF_OUTPUT_ROOT = ROOT / "experiments" / "summary" / "decision_risk_off_validation"
ALERT_OUTPUT_ROOT = ROOT / "experiments" / "summary" / "decision_alert_budget_validation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the decision-level validation suite used by the manuscript."
    )
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--block-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_step(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "command": [sys.executable, *args],
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def expected_outputs(include_bootstrap: bool) -> list[Path]:
    outputs = [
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
        OUTPUT_ROOT / "btc" / "tail_risk_concentration_summary_btc.md",
        OUTPUT_ROOT / "eth" / "tail_risk_concentration_summary_eth.md",
        OUTPUT_ROOT / "tail_risk_cross_asset_summary.csv",
        OUTPUT_ROOT / "tail_risk_cross_asset_summary.md",
        OUTPUT_ROOT / "btc" / "tail_risk_period_robustness_summary_btc.md",
        OUTPUT_ROOT / "eth" / "tail_risk_period_robustness_summary_eth.md",
        OUTPUT_ROOT / "tail_risk_period_robustness_cross_asset.csv",
    ]
    if include_bootstrap:
        outputs.extend(
            [
                OUTPUT_ROOT / "btc" / "tail_risk_bootstrap_summary_btc.md",
                OUTPUT_ROOT / "eth" / "tail_risk_bootstrap_summary_eth.md",
                OUTPUT_ROOT / "tail_risk_bootstrap_cross_asset.csv",
                OUTPUT_ROOT / "tail_risk_bootstrap_cross_asset.md",
            ]
        )
    return outputs


def main() -> None:
    args = parse_args()
    steps: list[dict[str, Any]] = []

    steps.append(run_step(["experiments/state_tail_risk_concentration.py"]))
    steps.append(run_step(["experiments/state_risk_filtering.py"]))
    steps.append(run_step(["experiments/state_risk_off_validation.py"]))
    steps.append(run_step(["experiments/state_alert_budget_validation.py"]))
    steps.append(run_step(["experiments/state_tail_risk_period_robustness.py"]))
    if not args.skip_bootstrap:
        steps.append(
            run_step(
                [
                    "experiments/state_tail_risk_bootstrap.py",
                    "--bootstrap-samples",
                    str(args.bootstrap_samples),
                    "--block-size",
                    str(args.block_size),
                    "--seed",
                    str(args.seed),
                ]
            )
        )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "suite": "decision_level_selective_tail_risk",
        "bootstrap_enabled": not args.skip_bootstrap,
        "bootstrap_samples": None if args.skip_bootstrap else args.bootstrap_samples,
        "block_size": None if args.skip_bootstrap else args.block_size,
        "seed": None if args.skip_bootstrap else args.seed,
        "steps": steps,
        "outputs": [],
    }
    failed = any(step["returncode"] != 0 for step in steps)
    for output in expected_outputs(include_bootstrap=not args.skip_bootstrap):
        manifest["outputs"].append(
            {
                "path": str(output.relative_to(ROOT)),
                "exists": output.exists(),
                "bytes": output.stat().st_size if output.exists() else None,
            }
        )
    failed = failed or any(not item["exists"] for item in manifest["outputs"])

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_ROOT / "decision_validation_suite_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if failed:
        print(f"Decision validation suite failed; see {manifest_path}")
        raise SystemExit(1)
    print(f"Decision validation suite completed; manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
