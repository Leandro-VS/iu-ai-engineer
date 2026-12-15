# Teste de fumaça do template (F6)

Roda o `train.py` do template em CPU com um Llama minúsculo criado na hora (sem baixar nada do
Hub) e um dataset de poucas linhas em cada formato. Confere que SFT, DPO, ORPO, KTO e CPT treinam
alguns passos e salvam o adapter e o tokenizer na raiz da pasta do modelo, sem a cópia `ref` do
DPO/KTO. O `iu_tracking` é trocado por um stub que imprime as métricas.

```bash
python -m venv /tmp/smoke && source /tmp/smoke/bin/activate
pip install torch "transformers>=4.46,<5" "peft>=0.13" "accelerate>=1.0" "trl>=0.19" boto3
bash spikes/f6-template-smoke/run.sh
```

Resultado em 10/12/2026 (torch 2.15 CPU, transformers 4.57.6, peft 0.22, TRL 1.20): as cinco
técnicas terminam com `[finish] Completed`. Não substitui o teste na AWS (GPU, QLoRA, DLC).

## F7 (14/12/2026): full fine-tuning e várias GPUs

Com o mesmo ambiente, `IU_TASK=sft-full`, `dpo-full` e `kto-full` num processo terminam e salvam
o modelo inteiro (`model.safetensors` + config + tokenizer). LoRA com DDP foi testado com
`torchrun --nproc_per_node 2` numa cópia do template com `ddp_backend="gloo"` (a CPU não tem
NCCL): os dois processos treinam e só o rank 0 grava. FSDP não roda em CPU ("fsdp only works in
distributed training" com o backend da CPU): fica para a validação em GPU (`TODO.md` → F7).
