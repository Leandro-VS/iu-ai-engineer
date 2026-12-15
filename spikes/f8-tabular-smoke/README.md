# Teste de fumaça do template tabular (F8)

Roda o `train.py` do template `tabular` localmente (sem AWS) com um dataset sintético de clientes
em CSV e Parquet. O `iu_tracking` usa o writer real com um S3 falso que grava em disco
(`<pasta>/run-*/s3/runs/run/`), então status, métricas por rodada, `eval/summary.json`, `_DONE` e
`error.json` ficam visíveis.

```bash
python -m venv /tmp/f8 && source /tmp/f8/bin/activate
pip install xgboost lightgbm scikit-learn pandas pyarrow
bash spikes/f8-tabular-smoke/run.sh /tmp/f8-smoke
```

Casos: XGBoost, LightGBM e RandomForest em classificação binária; XGBoost em regressão com canal
de validação (Parquet); LightGBM multiclasse; RandomForest em regressão com `problem_type: auto`;
e alvo ausente (deve falhar com `error.json` `target-missing`).

Resultado em 14/12/2026 (xgboost 3.4.1, lightgbm 4.7.0, scikit-learn 1.10.0, pandas 3.1.2):
todos `Completed` (accuracy ~0,77 e AUC ~0,77 no churn; R² ~0,97 em `spend`) e o caso do alvo
ausente `Failed` com a causa e a correção. Repetido com versões próximas das imagens nativas
(Python 3.10, pandas 1.5.3, numpy 1.x, scikit-learn 1.4.2, xgboost 2.1.4, lightgbm 4.3.0,
pyarrow 14): mesmo resultado. Não substitui o teste na AWS: as versões dos
containers nativos (XGBoost 3.0-5, scikit-learn 1.4-2) são mais antigas e o `ModelTrainer`
ainda não rodou com eles.
