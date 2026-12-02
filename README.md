# Hour Detective

Predicting how many hours a Hack Club project actually took, using project metadata and development activity.

## Model

A six-model ensemble trained on `log(1 + hours_spent)` to optimize RMSLE.

| Model | Cross-validation RMSLE |
|---|---:|
| HistGradientBoostingRegressor | 0.6601 |
| HistGradientBoostingClassifier | 0.6656 |
| ExtraTreesRegressor | 0.6747 |
| MLPRegressor | 0.6756 |
| SVR | 0.6790 |
| RidgeCV | 0.6906 |
| **Ensemble** | **0.6559** |

5-fold shuffled cross-validation, random seed 42.

CatBoost was tested as an additional model but excluded from the final configuration because it did not improve the ensemble's cross-validation score.

## Feature Engineering

The pipeline uses project activity, repository structure, code volume, dependencies, documentation, assets, and website metadata.

Additional engineered features capture development intensity, commit activity, code growth, repository complexity, and project characteristics.

## Run

```bash
python predict.py
```

For local cross-validation:

```bash
python predict.py --cv
```

## Evaluation

Metric: Root Mean Squared Logarithmic Error (RMSLE).

Lower is better.

**Best local CV RMSLE: 0.6559.**