# Hour Detective

A machine learning regression project for predicting reviewer-approved project hours in Hack Club's Hour Detective competition.

## Approach

This project uses a CatBoost regression model trained on project metadata and other extracted features.

- Predicts `hours_spent` using log-transformed targets (`log1p`).
- Handles missing categorical values using a dedicated placeholder.
- Excludes identifiers and target-derived columns from model features.
- Converts predictions back to the original scale using `expm1`.
- Clips predictions to the allowed range of 0–140.7 hours.

## Requirements

- Python 3.10+
- pandas
- numpy
- catboost

Install dependencies:

```bash
pip install pandas numpy catboost
```

## Running the model

The script expects `train.csv` and `test.csv` in the project directory.

Install dependencies:

    pip install pandas numpy catboost

Run:

    python predict.py

The script writes predictions to `predictions.csv`.

## Validation

The model was evaluated using 5-fold cross-validation with RMSLE as the evaluation metric.

Reported overall RMSLE: **0.66601**.