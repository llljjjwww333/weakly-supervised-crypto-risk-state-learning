#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/APIN1}"
cd "$PROJECT_ROOT"

RUN_ROOT="experiments/remote_3090_btc_backbone"
LOG_DIR="$RUN_ROOT/logs"
SUMMARY_DIR="$RUN_ROOT/summary"
mkdir -p "$LOG_DIR" "$SUMMARY_DIR"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "${REMOTE_CONDA_ENV:-ai}"
else
  if [ ! -f ".venv/bin/activate" ]; then
    rm -rf .venv
    python3 -m venv .venv
  fi
  source .venv/bin/activate
fi

python -m pip install -U pip wheel setuptools
python -m pip install numpy pandas pyarrow requests PyYAML scikit-learn scipy hmmlearn matplotlib seaborn

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

export PYTHONPATH="$PROJECT_ROOT"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

INPUT_PATH="data/processed/windows/1h/BTCUSDT_win48.parquet"
LABEL_PATH="data/labels/BTCUSDT_labels.parquet"
SEEDS=(7 42 123 2024 3407)
SHORT_SEEDS=(7 42 123)

run_train() {
  local name="$1"
  local seed="$2"
  shift 2
  local out_dir="$RUN_ROOT/runs/$name/seed_$seed"
  local log_path="$LOG_DIR/${name}_seed_${seed}.log"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/metrics.csv" ] && [ -f "$out_dir/test_predictions.parquet" ]; then
    echo "skip existing $name seed $seed"
    return
  fi
  echo "run $name seed $seed"
  python -m src.models.main.train_main \
    --input_path "$INPUT_PATH" \
    --output_dir "$out_dir" \
    --epochs 12 \
    --batch_size 256 \
    --load_batch_size 2048 \
    --seed "$seed" \
    "$@" 2>&1 | tee "$log_path"
}

for seed in "${SEEDS[@]}"; do
  run_train "gru_1l" "$seed" \
    --model_type gru \
    --hidden_dim 64 \
    --num_layers 1
done

for seed in "${SEEDS[@]}"; do
  run_train "tcn96_4l" "$seed" \
    --model_type tcn \
    --hidden_dim 96 \
    --num_layers 4
done

for seed in "${SEEDS[@]}"; do
  run_train "transformer_2l" "$seed" \
    --model_type transformer \
    --hidden_dim 64 \
    --num_layers 2 \
    --transformer_heads 4 \
    --transformer_ff_dim 256
done

for seed in "${SEEDS[@]}"; do
  run_train "patchtst_2l" "$seed" \
    --model_type patchtst \
    --hidden_dim 64 \
    --num_layers 2 \
    --transformer_heads 4 \
    --transformer_ff_dim 256 \
    --patch_len 16 \
    --patch_stride 8
done

for seed in "${SEEDS[@]}"; do
  run_train "patchtst_2l_invfreq" "$seed" \
    --model_type patchtst \
    --hidden_dim 64 \
    --num_layers 2 \
    --transformer_heads 4 \
    --transformer_ff_dim 256 \
    --patch_len 16 \
    --patch_stride 8 \
    --balance_mode empirical \
    --ce_class_weight_mode inverse_freq
done

for seed in "${SHORT_SEEDS[@]}"; do
  run_train "patchtst_3l_128" "$seed" \
    --model_type patchtst \
    --hidden_dim 128 \
    --num_layers 3 \
    --transformer_heads 8 \
    --transformer_ff_dim 512 \
    --patch_len 16 \
    --patch_stride 8
done

python scripts/summarize_remote_3090_btc.py \
  --run-root "$RUN_ROOT" \
  --label-path "$LABEL_PATH"

RETURN_STAGING="$RUN_ROOT/return_package"
rm -rf "$RETURN_STAGING"
mkdir -p "$RETURN_STAGING"
cp -r "$SUMMARY_DIR" "$RETURN_STAGING/"
cp -r "$LOG_DIR" "$RETURN_STAGING/"
mkdir -p "$RETURN_STAGING/runs"

find "$RUN_ROOT/runs" -mindepth 2 -maxdepth 2 -type d | while read -r run_dir; do
  rel="${run_dir#$RUN_ROOT/runs/}"
  mkdir -p "$RETURN_STAGING/runs/$rel"
  for file_name in history.csv metrics.csv train_args.json selection_summary.json test_predictions.parquet valid_predictions.parquet; do
    if [ -f "$run_dir/$file_name" ]; then
      cp "$run_dir/$file_name" "$RETURN_STAGING/runs/$rel/"
    fi
  done
done

tar -czf experiments/remote_3090_btc_backbone_return.tar.gz -C "$RETURN_STAGING" .
du -sh "$RUN_ROOT" experiments/remote_3090_btc_backbone_return.tar.gz
echo "DONE: $PROJECT_ROOT/experiments/remote_3090_btc_backbone_return.tar.gz"

