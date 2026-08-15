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

