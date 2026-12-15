"""Datasets minúsculos no formato de cada técnica (sft, dpo, orpo, kto, cpt)."""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
msgs = [{"role": "user", "content": "Oi"}, {"role": "assistant", "content": "Olá"}]
pref = {
    "prompt": "Como cancelo meu pedido?",
    "chosen": "Acesse Meus Pedidos.",
    "rejected": "Não sei.",
}
sets = {
    "sft": [{"prompt": "Quanto é 17 + 25?", "completion": "42"}] * 8 + [{"messages": msgs}] * 4,
    "dpo": [pref] * 8,
    "orpo": [pref] * 8,
    "kto": [
        {"prompt": "Como cancelo?", "completion": "Acesse Meus Pedidos.", "label": True},
        {"prompt": "Como cancelo?", "completion": "Não sei.", "label": False},
    ]
    * 4,
    "cpt": [{"text": "texto do domínio sobre pedidos e entregas " * 5}] * 8,
}
for name, rows in sets.items():
    (out / name).mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    (out / name / "train.jsonl").write_text("\n".join(lines))
