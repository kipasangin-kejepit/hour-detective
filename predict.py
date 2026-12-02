import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

MAX_HOURS = 140.7
BLEND_WEIGHT_LIGHTGBM = 0.50

def prepare_features(train: pd.DataFrame, test: pd.DataFrame):
    """Create matching CatBoost and LightGBM feature frames."""
    target_columns = ["hours_spent", "log_hours", "hours_bucket"]

    X_train = train.drop(columns=["project_id", *target_columns]).copy()
    X_test = test.drop(columns=["project_id", *target_columns], errors="ignore").copy()
    X_test = X_test.reindex(columns=X_train.columns)

    categorical_columns = X_train.select_dtypes(
        include=["object", "bool", "category"]
    ).columns.tolist()

    X_train_cat = X_train.copy()
    X_test_cat = X_test.copy()
    X_train_lgb = X_train.copy()
    X_test_lgb = X_test.copy()
    

    for column in categorical_columns:
        train_values = X_train[column].fillna("__MISSING__").astype(str)
        test_values = X_test[column].fillna("__MISSING__").astype(str)

        X_train_cat[column] = train_values
        X_test_cat[column] = test_values

        categories = pd.Index(
             pd.concat([train_values, test_values]).unique()
        )

        X_train_lgb[column] = pd.Categorical(
            train_values, categories=categories
        )
        X_test_lgb[column] = pd.Categorical(
            test_values, categories=categories
        )

    return (
        X_train_cat,
        X_test_cat,
        X_train_lgb,
        X_test_lgb,
        categorical_columns
    )

def main():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    required_targets = {"hours_spent", "log_hours", "hours_bucket"}
    missing_targets = required_targets.difference(train.columns)
    if missing_targets:
        raise ValueError(
            f"Missing required target columns: {sorted(missing_targets)}"
        )

    y = train["hours_spent"].astype(float)
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("hours_spent contains non-finite values.")
    if (y < 0).any() or (y > MAX_HOURS).any():
        raise ValueError(f"hours_spent must be between 0 and {MAX_HOURS}.")

    (
        X_train_cat,
        X_test_cat,
        X_train_lgb,
        X_test_lgb,
        categorical_columns
    ) = prepare_features(train, test)

    y_log = np.log1p(y)

    catboost_model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        verbose=False,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
    )
    catboost_model.fit(
        X_train_cat,
        y_log,
        cat_features=categorical_columns,
    )
    catboost_predictions = np.expm1(catboost_model.predict(X_test_cat))
    catboost_predictions = np.clip(catboost_predictions, 0, MAX_HOURS)

    lightgbm_model = LGBMRegressor(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=25,
        reg_lambda=5.0,
        reg_alpha=0.0,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="regression",
        verbosity=-1,
        n_jobs=4,
        random_state=42,
    )
    lightgbm_model.fit(
        X_train_lgb,
        y_log,
        categorical_feature=categorical_columns,
    )
    lightgbm_predictions = np.expm1(lightgbm_model.predict(X_test_lgb))
    lightgbm_predictions = np.clip(lightgbm_predictions, 0, MAX_HOURS)

    predictions = (
        (1.0 - BLEND_WEIGHT_LIGHTGBM) * catboost_predictions
        + BLEND_WEIGHT_LIGHTGBM * lightgbm_predictions
    )
    predictions = np.clip(predictions, 0, MAX_HOURS)

    assert len(predictions) == len(test)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()
    assert (predictions <= MAX_HOURS).all()

    if "project_id" in test.columns:
        project_ids = test["project_id"]
    else:
        project_ids = pd.Series(range(len(test)), name="project_id")

    output = pd.DataFrame(
        {
            "project_id": project_ids,
            "hours_spent": predictions
        }
    )
    output.to_csv("predictions.csv", index=False)
    print(f"Predictions saved: {len(output)}")
    print(
        "Mean predictions - "
        f"CatBoost: {catboost_predictions.mean():.3f}, "
        f"LightGBM: {lightgbm_predictions.mean():.3f}, "
        f"Blend: {predictions.mean():.3f}"
    )

if __name__ == "__main__":
    main()
