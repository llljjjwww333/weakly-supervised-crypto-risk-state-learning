# Experiment Outputs

Large experiment outputs are intentionally excluded from version control.

This includes:

- trained model checkpoints
- prediction parquet files
- evaluation CSV outputs
- seed-robustness runs
- ablation and rolling-window result trees

The repository keeps only the source code and runner scripts required to regenerate those outputs locally.

The multi-seed BTC backbone runner is available at
`scripts/run_remote_3090_btc.sh`. It covers GRU, TCN, Transformer, and
PatchTST-style configurations and calls
`scripts/summarize_remote_3090_btc.py` to aggregate classification,
stability, and risk-semantics diagnostics. Results from that run are
revision-specific validation outputs and should be interpreted as diagnostic
evidence rather than as a universal SOTA claim.

## Block-bootstrap sensitivity

The [sensitivity script](../src/evaluation/run_bootstrap_block_sensitivity.py)
lists the BTC prediction files in `MODEL_SPECS`. It expects labels under
`data/labels_improved/default/`, post-processed LogReg and HistGB predictions,
the main GRU predictions, and seed 42 predictions for the TCN and Transformer.
From the repository root, unpack the backbone runner's archive before running
the comparison.

```bash
mkdir -p remote_3090_btc_backbone_return
tar -xzf experiments/remote_3090_btc_backbone_return.tar.gz -C remote_3090_btc_backbone_return
python -m src.evaluation.run_bootstrap_block_sensitivity
```

## Decision-level validation

The suite evaluates state filtering, risk-off events, alert budgets, and
tail-risk concentration on BTC and ETH. Prepare cleaned hourly data under
`data/interim/spot/1h/`, labels under `data/labels_improved/default/`, and
the predictions and classification metrics listed in
[`DEFAULT_METHOD_SPECS`](state_tail_risk_concentration.py) for both assets.

```bash
python experiments/run_decision_validation_suite.py
python experiments/verify_decision_validation_outputs.py
```

The suite records each command, its exit status, and the output inventory in
`experiments/summary/selective_tail_risk_validation/decision_validation_suite_manifest.json`.

