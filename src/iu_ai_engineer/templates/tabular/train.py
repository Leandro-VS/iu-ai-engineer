"""Template de ML clássico do iu-ai-engineer (o `init --task xgboost|sklearn|lightgbm` copia este
arquivo para a pasta do job).

Roda dentro do training job, no container nativo da AWS (sagemaker-xgboost ou
sagemaker-scikit-learn; o LightGBM é instalado pelo requirements-lightgbm.txt). O `submit` envia
esta pasta junto com o pacote `iu_tracking`, que grava métricas, status e resumo no S3 enquanto o
job roda (é o que o `status`, o studio e o agente leem).

Famílias (IU_TASK, vem do `task` do job.yaml):
- xgboost:  gradient boosting (XGBoost). Métrica por rodada (árvore) no tracking.
- lightgbm: gradient boosting (LightGBM). Métrica por rodada no tracking.
- sklearn:  RandomForest do scikit-learn (troque o estimador na zona ✏️). Métricas no fim.

Dados: CSV com cabeçalho ou Parquet no canal `train` (e opcional `validation`). A coluna alvo,
o tipo de problema e as colunas de id vêm da seção `tabular` do job.yaml (IU_TABULAR).

COMO LER ESTE ARQUIVO: cada bloco tem uma marca.
  ✏️  PODE ALTERAR  É seu: feature engineering, o estimador do sklearn, parâmetros extras.
  ⚠️  CUIDADO       O job e as ferramentas dependem disto. Pode mudar sabendo o que acontece.
  🚫 NÃO ALTERAR    Contrato com o SageMaker e com o iu-ai-engineer.

Regras gerais:
- Hiperparâmetros vêm do job.yaml (`iu-ai-engineer set hyperparameters.max_depth=8`), não deste
  arquivo: o plano e o dimensionamento usam o job.yaml.
- Pacotes extras vão no requirements.txt. pandas, numpy e scikit-learn já vêm na imagem.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# 🚫 NÃO ALTERAR: tracking do iu-ai-engineer (o submit copia o pacote a cada envio).
from iu_tracking import S3RunWriter

# 🚫 NÃO ALTERAR: variáveis definidas pelo submit a partir do job.yaml.
TASK = os.environ.get("IU_TASK", "xgboost")
TABULAR = json.loads(os.environ.get("IU_TABULAR", "{}"))
TARGET = TABULAR.get("target", "target")
PROBLEM_TYPE = TABULAR.get("problem_type", "auto")
ID_COLUMNS = list(TABULAR.get("id_columns") or [])
TEST_SIZE = float(TABULAR.get("test_size", 0.2))

# 🚫 NÃO ALTERAR: pastas do SageMaker. O que estiver em MODEL_DIR vira o model.tar.gz no S3.
TRAIN_DIR = Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
VALIDATION_DIR = os.environ.get("SM_CHANNEL_VALIDATION")
MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))

# ⚠️ CUIDADO: defaults dos hiperparâmetros (o job.yaml sobrepõe). O dimensionamento usa
# num_round (xgboost/lightgbm) e n_estimators (sklearn) para estimar o tempo.
HP_DEFAULTS: dict = {
    "num_round": 200,  # xgboost/lightgbm: número de árvores (rodadas)
    "learning_rate": 0.1,
    "max_depth": 6,
    "early_stopping_rounds": 20,  # 0 desliga
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "n_estimators": 200,  # sklearn
    "min_samples_leaf": 1,  # sklearn
    "seed": 42,
}
# ✏️ PODE ALTERAR: até quantos valores distintos um alvo numérico conta como classe (auto).
CLASSIFICATION_MAX_CLASSES = 20


class DataProblem(RuntimeError):
    """Problema no dado que o usuário corrige no job.yaml ou no arquivo (vai para error.json)."""

    def __init__(self, code: str, message: str, fix: str) -> None:
        super().__init__(f"[{code}] {message} Como corrigir: {fix}")
        self.code, self.message, self.fix = code, message, fix


def load_hyperparameters() -> dict:
    """🚫 NÃO ALTERAR: junta SM_HPS (hiperparâmetros do job.yaml) com os defaults."""
    raw = json.loads(os.environ.get("SM_HPS", "{}"))
    hps = dict(HP_DEFAULTS)
    for key, value in raw.items():
        default = HP_DEFAULTS.get(key)
        if isinstance(value, str) and default is not None and not isinstance(default, str):
            value = int(float(value)) if isinstance(default, int) else float(value)
        hps[key] = value
    return hps


HP = load_hyperparameters()


def read_folder(folder: Path) -> pd.DataFrame:
    """⚠️ CUIDADO: lê todos os .csv/.parquet da pasta do canal. Outro formato exige mudar aqui."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".csv", ".parquet", ".pq"))
    if not files:
        raise DataProblem(
            "no-data",
            f"Nenhum .csv ou .parquet em {folder}.",
            "Aponte train_data para um arquivo .csv (com cabeçalho) ou .parquet.",
        )
    frames = [
        pd.read_parquet(p) if p.suffix.lower() in (".parquet", ".pq") else pd.read_csv(p)
        for p in files
    ]
    return pd.concat(frames, ignore_index=True)


def infer_problem(y: pd.Series) -> str:
    if PROBLEM_TYPE in ("classification", "regression"):
        return PROBLEM_TYPE
    numeric = pd.api.types.is_numeric_dtype(y)
    return (
        "regression" if numeric and y.nunique() > CLASSIFICATION_MAX_CLASSES else "classification"
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """✏️ PODE ALTERAR: feature engineering. Recebe as colunas sem o alvo e sem os ids.

    Padrão: texto vira categoria (códigos numéricos), o resto fica como está. XGBoost e LightGBM
    lidam com valores faltantes; o sklearn recebe -1 no lugar (veja fit_sklearn)."""
    out = df.copy()
    for col in out.columns:
        # Qualquer coluna não numérica (texto, categoria; inclui o dtype "str" do pandas 3).
        if not (pd.api.types.is_numeric_dtype(out[col]) or pd.api.types.is_bool_dtype(out[col])):
            codes = out[col].astype("category").cat.codes
            out[col] = codes.where(codes >= 0)  # faltante vira NaN, não -1
    return out


def split(df: pd.DataFrame, problem: str):
    """⚠️ CUIDADO: separa features e alvo; sem canal de validação, separa TEST_SIZE do treino."""
    from sklearn.model_selection import train_test_split

    if TARGET not in df.columns:
        shown = ", ".join(map(str, df.columns[:12]))
        raise DataProblem(
            "target-missing",
            f"A coluna alvo '{TARGET}' não está no dataset. Colunas: {shown}.",
            "Ajuste tabular.target no job.yaml para o nome exato da coluna.",
        )
    df = df.dropna(subset=[TARGET])
    drop = [TARGET] + [c for c in ID_COLUMNS if c in df.columns]
    if VALIDATION_DIR:
        # Treino e validação passam juntos pelo prepare_features: as categorias recebem os
        # mesmos códigos nos dois.
        val = read_folder(Path(VALIDATION_DIR)).dropna(subset=[TARGET])
        both = pd.concat([df, val], ignore_index=True)
        x = prepare_features(both.drop(columns=drop))
        n = len(df)
        return x.iloc[:n], x.iloc[n:], df[TARGET], val[TARGET]
    x, y = prepare_features(df.drop(columns=drop)), df[TARGET]
    stratify = y if problem == "classification" and y.value_counts().min() >= 2 else None
    return train_test_split(
        x, y, test_size=TEST_SIZE, random_state=int(HP["seed"]), stratify=stratify
    )


def encode_labels(y_train: pd.Series, y_val: pd.Series):
    """Classes viram 0..n-1 (exigido por XGBoost/LightGBM). Devolve também a lista de classes."""
    classes = sorted(pd.concat([y_train, y_val]).astype(str).unique())
    index = {c: i for i, c in enumerate(classes)}
    return y_train.astype(str).map(index), y_val.astype(str).map(index), classes


def fit_xgboost(x_train, y_train, x_val, y_val, problem, n_classes, log):
    """✏️ PODE ALTERAR: parâmetros do XGBoost (mantenha o callback de log e o model.json)."""
    import xgboost as xgb

    params = {
        "eta": float(HP["learning_rate"]),
        "max_depth": int(HP["max_depth"]),
        "subsample": float(HP["subsample"]),
        "colsample_bytree": float(HP["colsample_bytree"]),
        "seed": int(HP["seed"]),
        "tree_method": "hist",
        "device": "cuda" if os.environ.get("SM_NUM_GPUS", "0") not in ("", "0") else "cpu",
    }
    if problem == "regression":
        params.update(objective="reg:squarederror", eval_metric="rmse")
    elif n_classes > 2:
        params.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
    else:
        params.update(objective="binary:logistic", eval_metric="logloss")

    class Log(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            log(
                epoch + 1, {f"{d}_{m}": v[-1] for d, ms in evals_log.items() for m, v in ms.items()}
            )
            return False

    dtrain = xgb.DMatrix(x_train, label=y_train)
    dval = xgb.DMatrix(x_val, label=y_val)
    stop = int(HP["early_stopping_rounds"]) or None
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=int(HP["num_round"]),
        evals=[(dtrain, "train"), (dval, "validation")],
        early_stopping_rounds=stop,
        callbacks=[Log()],
        verbose_eval=False,
    )
    # 🚫 NÃO ALTERAR: formato e nome do arquivo do modelo (o resumo e a documentação usam).
    booster.save_model(str(MODEL_DIR / "model.json"))
    importance = booster.get_score(importance_type="gain")

    def predict(x):
        return booster.predict(xgb.DMatrix(x), iteration_range=(0, booster.best_iteration + 1))

    return predict, importance, "model.json"


def fit_lightgbm(x_train, y_train, x_val, y_val, problem, n_classes, log):
    """✏️ PODE ALTERAR: parâmetros do LightGBM (mantenha o callback de log e o model.txt)."""
    import lightgbm as lgb

    params = {
        "learning_rate": float(HP["learning_rate"]),
        "max_depth": int(HP["max_depth"]),
        "bagging_fraction": float(HP["subsample"]),
        "feature_fraction": float(HP["colsample_bytree"]),
        "seed": int(HP["seed"]),
        "verbosity": -1,
    }
    if problem == "regression":
        params.update(objective="regression", metric="rmse")
    elif n_classes > 2:
        params.update(objective="multiclass", num_class=n_classes, metric="multi_logloss")
    else:
        params.update(objective="binary", metric="binary_logloss")

    def callback(env):
        log(
            env.iteration + 1,
            {f"{name}_{metric}": value for name, metric, value, _ in env.evaluation_result_list},
        )

    callbacks = [callback]
    if int(HP["early_stopping_rounds"]):
        callbacks.append(lgb.early_stopping(int(HP["early_stopping_rounds"]), verbose=False))
    train_set = lgb.Dataset(x_train, label=y_train)
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=int(HP["num_round"]),
        valid_sets=[train_set, lgb.Dataset(x_val, label=y_val, reference=train_set)],
        valid_names=["train", "validation"],
        callbacks=callbacks,
    )
    booster.save_model(str(MODEL_DIR / "model.txt"))  # 🚫 NÃO ALTERAR: nome do arquivo
    importance = dict(
        zip(booster.feature_name(), booster.feature_importance("gain").tolist(), strict=True)
    )

    def predict(x):
        return booster.predict(x, num_iteration=booster.best_iteration or None)

    return predict, importance, "model.txt"


def fit_sklearn(x_train, y_train, x_val, y_val, problem, n_classes, log):
    """✏️ PODE ALTERAR: o estimador (RandomForest é o ponto de partida; troque por outro do
    scikit-learn com fit/predict). Mantenha o model.joblib."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    cls = RandomForestRegressor if problem == "regression" else RandomForestClassifier
    model = cls(
        n_estimators=int(HP["n_estimators"]),
        max_depth=int(HP["max_depth"]) or None,
        min_samples_leaf=int(HP["min_samples_leaf"]),
        random_state=int(HP["seed"]),
        n_jobs=-1,
    )
    model.fit(x_train.fillna(-1), y_train)
    joblib.dump(model, MODEL_DIR / "model.joblib")  # 🚫 NÃO ALTERAR: nome do arquivo
    importance = dict(zip(x_train.columns, model.feature_importances_.tolist(), strict=True))

    def predict(x):
        x = x.fillna(-1)
        return model.predict(x) if problem == "regression" else model.predict_proba(x)

    return predict, importance, "model.joblib"


def final_metrics(problem: str, y_true, raw, n_classes: int) -> dict:
    """⚠️ CUIDADO: métricas do resumo (o studio e o agente comparam runs por elas)."""
    from sklearn import metrics

    y_true = np.asarray(y_true)
    if problem == "regression":
        pred = np.asarray(raw).reshape(-1)
        return {
            "rmse": float(np.sqrt(metrics.mean_squared_error(y_true, pred))),
            "mae": float(metrics.mean_absolute_error(y_true, pred)),
            "r2": float(metrics.r2_score(y_true, pred)),
        }
    proba = np.asarray(raw)
    if proba.ndim == 1:  # binário: probabilidade da classe 1
        proba = np.column_stack([1 - proba, proba])
    pred = proba.argmax(axis=1)
    out = {
        "accuracy": float(metrics.accuracy_score(y_true, pred)),
        "f1_macro": float(metrics.f1_score(y_true, pred, average="macro")),
        "logloss": float(metrics.log_loss(y_true, proba, labels=list(range(proba.shape[1])))),
    }
    if n_classes == 2 and len(set(y_true)) == 2:
        out["auc"] = float(metrics.roc_auc_score(y_true, proba[:, 1]))
    return out


def utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")  # noqa: UP017


def main() -> None:
    # 🚫 NÃO ALTERAR: a ordem (heartbeat, environment.json, treino, modelo, eval/summary.json,
    # finish) é o que o status e o studio usam para mostrar as fases e o resultado.
    started = time.time()
    timings: dict = {"script_started_at": utc_iso(started)}
    writer = S3RunWriter.from_env(flush_every_steps=20, flush_every_seconds=15)
    writer.heartbeat("starting")
    writer.log_json("hyperparameters.json", {"hyperparameters": HP, "tabular": TABULAR})
    try:
        writer.log_json(
            "environment.json",
            {"python": sys.version.split()[0], "platform": platform.platform(), "task": TASK},
        )
        t0 = time.time()
        df = read_folder(TRAIN_DIR)
        # Sem a coluna alvo, o split() falha com a mensagem certa (target-missing).
        has_target = TARGET in df.columns
        problem = infer_problem(df[TARGET].dropna()) if has_target else "classification"
        x_train, x_val, y_train, y_val = split(df, problem)
        classes: list[str] | None = None
        n_classes = 0
        if problem == "classification":
            y_train, y_val, classes = encode_labels(y_train, y_val)
            n_classes = len(classes)
        timings["data_prep_seconds"] = round(time.time() - t0, 2)
        print(
            f"Dados: {len(x_train)} linhas de treino, {len(x_val)} de validação, "
            f"{x_train.shape[1]} features, problema: {problem}"
            + (f" ({n_classes} classes)" if classes else "")
        )

        def log(step: int, values: dict) -> None:
            writer.log_metrics(step, values)

        rounds = int(HP["n_estimators"] if TASK == "sklearn" else HP["num_round"])
        writer.set_total_steps(None if TASK == "sklearn" else rounds)
        writer.heartbeat("training")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        fit = {"xgboost": fit_xgboost, "lightgbm": fit_lightgbm}.get(TASK, fit_sklearn)
        t0 = time.time()
        predict, importance, model_file = fit(
            x_train, y_train, x_val, y_val, problem, n_classes, log
        )
        timings["train_seconds"] = round(time.time() - t0, 2)

        result = final_metrics(problem, y_val, predict(x_val), n_classes)
        writer.log_metrics(rounds, {f"final_{k}": v for k, v in result.items()})
        top = dict(sorted(importance.items(), key=lambda kv: -kv[1])[:20])
        # 🚫 NÃO ALTERAR: metadados ao lado do modelo (quem for usar o modelo precisa saber as
        # colunas, a ordem e as classes).
        (MODEL_DIR / "iu_model.json").write_text(
            json.dumps(
                {
                    "task": TASK,
                    "model_file": model_file,
                    "problem_type": problem,
                    "target": TARGET,
                    "features": list(map(str, x_train.columns)),
                    "classes": classes,
                    "id_columns": ID_COLUMNS,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        timings["script_seconds"] = round(time.time() - started, 2)
        writer.log_json(
            "eval/summary.json",
            {
                "task": TASK,
                "problem_type": problem,
                "rows": {"train": len(x_train), "validation": len(x_val)},
                "features": int(x_train.shape[1]),
                "classes": classes,
                "metrics": result,
                "feature_importance": top,
                "model_file": model_file,
                "timings": timings,
            },
        )
        print("Métricas de validação:", json.dumps(result, indent=2))
        writer.finish("Completed")
    except DataProblem as exc:
        # 🚫 NÃO ALTERAR: error.json leva a causa e a correção ao `status` e ao agente.
        writer.log_json("error.json", {"code": exc.code, "message": exc.message, "fix": exc.fix})
        writer.finish("Failed")
        raise
    except Exception:
        writer.finish("Failed")
        raise


if __name__ == "__main__":
    main()
