import pandas as pd
import numpy as np
from catboost import CatBoostRegressor

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

y = train["hours_spent"]

drop_cols = [
    "project_id",
    "hours_spent",
    "log_hours",
    "hours_bucket"
]

X_train = train.drop(columns=drop_cols)
X_test = test.drop(columns=["project_id"])

X_test = X_test.reindex(columns=X_train.columns)

cat_cols = X_train.select_dtypes(
    include=["object", "bool"]
).columns.tolist()

for col in cat_cols:
    X_train[col] = X_train[col].fillna("__MISSING__").astype(str)
    X_test[col] = X_test[col].fillna("__MISSING__").astype(str)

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
    X_train,
    np.log1p(y),
    cat_features=cat_cols,
)

predictions = np.clip(
    np.expm1(model.predict(X_test)), 
    0, 
    140.7
)

assert len(predictions) == len(test)
assert np.isfinite(predictions).all()
assert (predictions >= 0).all()
assert (predictions <= 140.7).all()

output = pd.DataFrame({
    "project_id": test["project_id"],
    "hours_spent": predictions
})

output.to_csv("predictions.csv", index=False)

print("Predictions saved:", len(output))
