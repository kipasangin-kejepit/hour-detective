import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_squared_log_error

df = pd.read_csv("train.csv")

y = df["hours_spent"]

X = df.drop(columns=[
    "project_id",
    "hours_spent",
    "log_hours",
    "hours_bucket"
])

cat_cols = X.select_dtypes(
    include=["object", "bool"]
 ).columns.tolist()

for col in cat_cols:
    X[col] = X[col].fillna("__MISSING__").astype(str)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof = np.zeros(len(df))

for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):

    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        verbose=False,
        random_seed=42,
        thread_count=4
    )

    model.fit(
        X.iloc[train_idx],
        np.log1p(y.iloc[train_idx]),
        cat_features=cat_cols,
    )

    predictions = np.expm1(
        model.predict(X.iloc[val_idx])
    ).clip(0, 140.7)

    oof[val_idx] = predictions

    score = np.sqrt(
        mean_squared_log_error(
            y.iloc[val_idx],
            predictions
        )
    )

    print(f"Fold {fold}: RMSLE = {score:.5f}")

overall = np.sqrt(mean_squared_log_error(y, oof))

print("\nOverall RMSLE:", round(overall, 5))