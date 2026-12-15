#!/usr/bin/env bash
# Teste de fumaça do template tabular (F8). Uso: bash spikes/f8-tabular-smoke/run.sh [pasta]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
WORK=${1:-/tmp/f8-smoke}
python "$HERE/make_data.py" "$WORK/data"

run() {  # run <task> <alvo> <problem_type> <arquivo de treino> [arquivo de validação]
  local dir="$WORK/run-$1-$2"
  rm -rf "$dir" && mkdir -p "$dir/train" "$dir/model"
  cp "$WORK/data/$4" "$dir/train/"
  if [ -n "${5:-}" ]; then
    mkdir -p "$dir/val" && cp "$WORK/data/$5" "$dir/val/"
    export SM_CHANNEL_VALIDATION="$dir/val"
  else
    unset SM_CHANNEL_VALIDATION
  fi
  echo "=== $1 alvo=$2 ($3) $4 ${5:-}"
  PYTHONPATH="$HERE/stub" IU_TASK=$1 SM_CHANNEL_TRAIN="$dir/train" SM_MODEL_DIR="$dir/model" \
    IU_RUN_DIR="$dir/s3" \
    IU_TABULAR="{\"target\":\"$2\",\"problem_type\":\"$3\",\"id_columns\":[\"customer_id\"]}" \
    SM_HPS='{"num_round":"60","n_estimators":"50","max_depth":"4"}' \
    python "$ROOT/src/iu_ai_engineer/templates/tabular/train.py" 2>&1 \
    | grep -E "^Dados|accuracy|rmse|\"auc|\"r2|Error:" || true
  echo "    _DONE: $(cat "$dir/s3/runs/run/_DONE")  modelo: $(ls "$dir/model" | tr '\n' ' ')"
}

run xgboost churn auto churn.csv
run lightgbm churn auto churn.csv
run sklearn churn auto churn.csv
run xgboost spend regression train.parquet val.parquet
run lightgbm tier auto train.parquet val.parquet
run sklearn spend auto churn.csv
run xgboost nao_existe auto churn.csv   # esperado: Failed com error.json target-missing
cat "$WORK/run-xgboost-nao_existe/s3/runs/run/error.json"; echo
