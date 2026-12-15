"""Dataset sintético de clientes (CSV e Parquet) para o teste de fumaça do template tabular."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
n = 3000
df = pd.DataFrame(
    {
        "customer_id": range(n),
        "age": rng.integers(18, 80, n),
        "plan": rng.choice(["basic", "pro", "max"], n),
        "usage": rng.normal(10, 3, n),
        "tickets": rng.poisson(1, n),
    }
)
df.loc[rng.random(n) < 0.05, "usage"] = np.nan
logit = 0.05 * (df.age - 40) - 0.3 * df.usage.fillna(10) + 0.8 * df.tickets + (df.plan == "basic")
df["churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
df["spend"] = 50 + 3 * df.age + 20 * df.tickets + rng.normal(0, 10, n)
df["tier"] = pd.cut(df.age, [0, 30, 50, 100], labels=["a", "b", "c"]).astype(str)
df.to_csv(out / "churn.csv", index=False)
df.iloc[:2500].to_parquet(out / "train.parquet")
df.iloc[2500:].to_parquet(out / "val.parquet")
