#!/usr/bin/env bash
# Teste de fumaça do template de treino em CPU: as cinco técnicas com um modelo minúsculo.
# Precisa de um venv com: torch transformers<5 peft accelerate trl (o requirements do template).
# Uso: bash spikes/f6-template-smoke/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TRAIN="$HERE/../../src/iu_ai_engineer/templates/lora-sft/train.py"
WORK="$(mktemp -d)"
python "$HERE/make_model.py" "$WORK/model"
python "$HERE/make_data.py" "$WORK/data"
for t in sft dpo orpo kto cpt; do
  echo "=== $t"
  mkdir -p "$WORK/out/$t"
  TRL_EXPERIMENTAL_SILENCE=1 PYTHONWARNINGS=ignore PYTHONPATH="$HERE/stub" \
  IU_TASK="$t-lora" SM_CHANNEL_TRAIN="$WORK/data/$t" SM_CHANNEL_MODEL="$WORK/model" \
  SM_MODEL_DIR="$WORK/out/$t" \
  SM_HPS='{"max_steps":"3","per_device_train_batch_size":"2","max_length":"64","max_prompt_length":"32"}' \
  python "$TRAIN" 2>&1 | grep -E "\[finish\]|Traceback|Error" || true
  ls "$WORK/out/$t"
done
