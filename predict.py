#!/usr/bin/env python3
"""
Hour Detective - predict the hours a reviewer approved for each project.

    python predict.py          reads train.csv + test.csv (next to this file), writes predictions.csv
    python predict.py --cv     5-fold cross-validation on train.csv, prints RMSLE per model and for the blend

Model: a weighted blend of six scikit-learn models trained on log(1 + hours), the scale RMSLE scores:
  - gradient-boosted trees (5 seeds, monotone in commits / active days / lines / files / span)
  - extra trees
  - support-vector regression on log-scaled features
  - a small neural net (3 seeds)
  - a boosted classifier over 8 hour bands (expected log-hours from the band probabilities)
  - ridge regression
Optional: if CatBoost is installed it is checked on a hold-out split and, only if it is at least
as good as the boosted trees there, blended in at a small weight. Any failure falls back silently.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
LO, HI = 0.1, 140.7                 # label range (hours are capped at 140.7)
USE_CATBOOST = False                # disabled: it did not improve validation
CATBOOST_WEIGHT = 0.25
SPECIALIST_ALPHA = 0.20
SPECIALIST_THRESHOLD = 30.0
TIME_BUDGET_S = 330                 # optional work is skipped after this many seconds

# blend weights (fitted with non-negative least squares on out-of-fold predictions, 5-fold x 2 repeats)
WEIGHTS = {"hgb": 0.45, "extra_trees": 0.25, "svr": 0.12, "mlp": 0.08, "hgb_bins": 0.05, "ridge": 0.05}

LABELS = ["hours_spent", "log_hours", "hours_bucket"]
BOOL = ["uses_game_engine", "has_tests", "has_ci_config", "has_dockerfile", "has_backend", "has_database",
        "has_custom_art", "readme_has_install_instructions", "has_license", "has_docs_folder", "url_is_live",
        "is_mobile_responsive", "has_custom_domain", "is_multiplayer", "mentions_ai_api",
        "is_clone_or_tutorial", "is_forked_from_template"]
ORD = {"author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
       "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
       "commit_cadence": {"sporadic": 0, "daily": 1, "frequent": 2}}
CAT = ["primary_language", "framework", "hosting_type", "project_category"]
MONO = ["active_commit_days", "num_commits", "lines_added_total", "lines_of_code",
        "num_source_files", "project_span_days"]
HGB_PARAMS = dict(learning_rate=0.03, max_iter=250, max_leaf_nodes=31, min_samples_leaf=80,
                  l2_regularization=1.0, max_features=0.5)


def log(msg):
    print(f"[predict] {msg}", file=sys.stderr, flush=True)


def cwd():
    try:
        return os.getcwd()
    except Exception:
        return HERE


def find(name):
    for d in (HERE, cwd()):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found next to predict.py or in {cwd()}")


# ----------------------------------------------------------------------------- features
def base(df, columns):
    """Clean the raw columns into numbers (booleans 0/1, ordered buckets) plus string categories."""
    X = pd.DataFrame(index=range(len(df)))
    for c in columns:
        X[c] = df[c].values if c in df.columns else np.nan
    for c in BOOL:
        if c in X:
            X[c] = (X[c].astype(str).str.strip().str.lower()
                    .map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}))
    for c, m in ORD.items():
        if c in X:
            X[c] = X[c].astype(str).str.strip().map(m)
    for c in CAT:
        if c in X:
            X[c] = pd.Series(X[c].values, dtype=object).where(pd.notna(X[c].values), "nan").astype(str).values
    for c in X.columns:
        if c not in CAT:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def eng(X):
    """Ratios and counts that describe how the work was spread out."""
    X = X.copy()
    nc, ad, sp = X.num_commits, X.active_commit_days, X.project_span_days
    la, ld, loc = X.lines_added_total, X.lines_deleted_total, X.lines_of_code
    p1 = X.pct_code_in_first_commit
    X["commits_per_active_day"] = nc / (ad + 1)
    X["active_ratio"] = ad / (sp + 1)
    X["la_per_active_day"] = la / (ad + 1)
    X["loc_per_active_day"] = loc / (ad + 1)
    X["la_per_commit"] = la / (nc + 1)
    X["la_over_loc"] = la / (loc + 10)
    X["first_commit_lines"] = p1 * la
    X["lines_after_first"] = (1 - p1) * la
    X["loc_after_first"] = (1 - p1) * loc
    X["max_commit_share"] = X.max_lines_in_one_commit / (la + 10)
    X["n_generic"] = X.pct_generic_commit_msgs * nc
    X["n_nongeneric"] = (1 - X.pct_generic_commit_msgs) * nc
    X["msg_chars_total"] = X.avg_commit_msg_length * nc
    X["n_late"] = X.pct_commits_late_night * nc
    X["merge_share"] = X.num_merge_commits / (nc + 1)
    X["loc_per_file"] = loc / (X.num_source_files + 1)
    X["files_per_dir"] = X.num_source_files / (X.num_directories + 1)
    X["deps_per_kloc"] = X.num_dependencies / (loc / 1000 + 1)
    X["asset_files"] = X.num_image_files + X.num_audio_files + X.num_3d_model_files + X.num_font_files
    X["readme_total"] = X.readme_num_headings + X.readme_num_images + X.readme_num_code_blocks
    X["gh_social"] = X.stars + X.forks + X.num_issues + X.num_pull_requests + X.num_releases
    X["log_la_x_ad"] = np.log1p(la) + np.log1p(ad)
    X["log_nc_x_ad"] = np.log1p(nc) + np.log1p(ad)
    X["churn_lines"] = np.minimum(la, ld)
    return X


def features(train, test):
    cols = [c for c in train.columns if c not in LABELS and c != "project_id"]
    return eng(base(train, cols)), eng(base(test, cols))


def tree_frames(A, B, min_count=10):
    """Categories -> integer codes (rare ones grouped); returns frames + categorical mask."""
    A, B = A.copy(), B.copy()
    for c in CAT:
        vc = A[c].value_counts()
        keep = list(vc.index[vc >= min_count])
        code = {k: i for i, k in enumerate(keep)}
        rare = len(keep)
        A[c] = A[c].map(code).fillna(rare).astype(float)
        B[c] = B[c].map(code).fillna(rare).astype(float)
    mask = np.array([c in CAT for c in A.columns])
    return A, B, mask


def dense_frames(A, B, min_count=10):
    """Log-scale skewed counts, impute + missing flags, clip, standardise, one-hot categories."""
    outA, outB = {}, {}
    for c in A.columns:
        if c in CAT:
            continue
        a, b = A[c].astype(float), B[c].astype(float)
        if a.min() >= 0 and a.max() > 20:
            a, b = np.log1p(a), np.log1p(b.clip(lower=0))
        if a.isna().any():
            outA[c + "_na"] = a.isna().astype(float)
            outB[c + "_na"] = b.isna().astype(float)
        med = a.median()
        med = 0.0 if pd.isna(med) else med
        a, b = a.fillna(med), b.fillna(med)
        lo, hi = a.quantile(0.001), a.quantile(0.999)
        a, b = a.clip(lo, hi), b.clip(lo, hi)
        mu, sd = a.mean(), a.std() + 1e-9
        outA[c], outB[c] = (a - mu) / sd, (b - mu) / sd
    for c in CAT:
        vc = A[c].value_counts()
        for k in vc.index[vc >= min_count]:
            outA[f"{c}={k}"] = (A[c] == k).astype(float)
            outB[f"{c}={k}"] = (B[c] == k).astype(float)
    DA, DB = pd.DataFrame(outA), pd.DataFrame(outB)[list(outA)]
    keep = DA.columns[DA.std() > 0]
    return DA[keep].values, DB[keep].values


# ----------------------------------------------------------------------------- models
def make_hgb(cls, mask, columns, seed, mono=True, **params):
    p = dict(params)
    if mono:
        p["monotonic_cst"] = [1 if c in MONO else 0 for c in columns]
    try:
        return cls(categorical_features=mask, random_state=seed, **p)
    except TypeError:  # older scikit-learn without max_features
        p.pop("max_features", None)
        return cls(categorical_features=mask, random_state=seed, **p)


def m_hgb(A, B, y, seeds=(0, 1, 2, 3, 4)):
    TA, TB, mask = tree_frames(A, B)
    preds = [make_hgb(HistGradientBoostingRegressor, mask, TA.columns, s, **HGB_PARAMS).fit(TA, y).predict(TB)
             for s in seeds]
    return np.mean(preds, axis=0)


def m_hgb_bins(A, B, y, nbins=8):
    TA, TB, mask = tree_frames(A, B)
    edges = np.quantile(y, np.linspace(0, 1, nbins + 1)[1:-1])
    band = np.digitize(y, edges)
    params = dict(learning_rate=0.03, max_iter=200, max_leaf_nodes=15, min_samples_leaf=60,
                  l2_regularization=1.0, max_features=0.5)
    clf = make_hgb(HistGradientBoostingClassifier, mask, TA.columns, 0, mono=False, **params).fit(TA, band)
    means = np.array([y[band == k].mean() for k in clf.classes_])
    return clf.predict_proba(TB) @ means


def m_extra_trees(A, B, y):
    TA = pd.get_dummies(A, columns=CAT, dtype=float)
    TB = pd.get_dummies(B, columns=CAT, dtype=float).reindex(columns=TA.columns, fill_value=0)
    et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0)
    return et.fit(TA.fillna(-1), y).predict(TB.fillna(-1))


def m_svr(A, B, y):
    DA, DB = dense_frames(A, B)
    return SVR(C=1.0, epsilon=0.2, gamma="scale").fit(DA, y).predict(DB)


def m_ridge(A, B, y):
    DA, DB = dense_frames(A, B)
    return RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(DA, y).predict(DB)


def m_mlp(A, B, y, seeds=(0, 1, 2)):
    DA, DB = dense_frames(A, B)
    mu = y.mean()
    preds = []
    for s in seeds:
        net = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=3.0, learning_rate_init=1e-3, max_iter=300,
                           early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=s)
        preds.append(net.fit(DA, y - mu).predict(DB) + mu)
    return np.mean(preds, axis=0)


MODELS = {"hgb": m_hgb, "extra_trees": m_extra_trees, "svr": m_svr, "mlp": m_mlp,
          "hgb_bins": m_hgb_bins, "ridge": m_ridge}


def rmse(p, y):
    return float(np.sqrt(np.mean((np.clip(p, np.log1p(LO), np.log1p(HI)) - y) ** 2)))


def specialist_blend(A, B, y, base_pred):
    """Conservative high-hour expert, gated by a classifier trained within this fold."""
    high = np.expm1(y) >= SPECIALIST_THRESHOLD
    if int(high.sum()) < 80:
        return base_pred

    TA, TB, mask = tree_frames(A, B)
    gate = make_hgb(
        HistGradientBoostingClassifier, mask, TA.columns, 42, mono=False,
        learning_rate=0.04, max_iter=180, max_leaf_nodes=15,
        min_samples_leaf=35, l2_regularization=3.0, max_features=0.7
    )
    gate.fit(TA, high.astype(int))
    p_high = gate.predict_proba(TB)[:, 1]

    expert = make_hgb(
        HistGradientBoostingRegressor, mask, TA.columns, 42, mono=False,
        learning_rate=0.035, max_iter=180, max_leaf_nodes=15,
        min_samples_leaf=8, l2_regularization=3.0, max_features=0.8
    )
    expert.fit(TA.loc[high], y[high])
    high_pred = expert.predict(TB)

    return base_pred + SPECIALIST_ALPHA * p_high * (high_pred - base_pred)


# ----------------------------------------------------------------------------- optional CatBoost
def cb_frame(X):
    X = X.copy()
    for c in CAT:
        X[c] = X[c].astype(str).astype(object)
    return X


def catboost_predict(A, B, y, t0, verbose=True):
    """Hold-out check against the boosted trees; returns log-predictions for B or None."""
    if not USE_CATBOOST:
        return None
    try:
        from catboost import CatBoostRegressor
    except Exception:
        if verbose:
            log("CatBoost not installed - using the scikit-learn blend only")
        return None
    try:
        CA, CB = cb_frame(A), cb_frame(B)
        cat_idx = [CA.columns.get_loc(c) for c in CAT]
        idx = np.random.RandomState(2026).permutation(len(CA))
        cut = int(0.8 * len(CA))
        tr, va = idx[:cut], idx[cut:]
        common = dict(learning_rate=0.04, depth=6, l2_leaf_reg=5, loss_function="RMSE", random_seed=0,
                      verbose=0, allow_writing_files=False)
        check = CatBoostRegressor(iterations=2000, od_type="Iter", od_wait=150, **common)
        check.fit(CA.iloc[tr], y[tr], cat_features=cat_idx, eval_set=(CA.iloc[va], y[va]), use_best_model=True)
        cb_score = rmse(check.predict(CA.iloc[va]), y[va])
        ref_score = rmse(m_hgb(A.iloc[tr].reset_index(drop=True), A.iloc[va].reset_index(drop=True),
                               y[tr], seeds=(0,)), y[va])
        best = check.get_best_iteration()
        n_iter = int(max(200, min(3000, (best if best else 1000) * 1.15)))
        if verbose:
            log(f"CatBoost hold-out RMSLE {cb_score:.4f} vs boosted trees {ref_score:.4f} ({n_iter} iterations)")
        if not np.isfinite(cb_score) or cb_score > ref_score + 0.01:
            if verbose:
                log("CatBoost not good enough on the hold-out - skipped")
            return None
        if time.time() - t0 > TIME_BUDGET_S:
            log("time budget reached - CatBoost skipped")
            return None
        final = CatBoostRegressor(iterations=n_iter, **common)
        final.fit(CA, y, cat_features=cat_idx)
        p = np.asarray(final.predict(CB), dtype=float).ravel()
        return p if len(p) == len(B) and np.all(np.isfinite(p)) else None
    except Exception as e:  # never let the optional model break the run
        log(f"CatBoost skipped ({type(e).__name__}: {e})")
        return None


# ----------------------------------------------------------------------------- blend
def fit_predict(train, test, t0, verbose=True, return_parts=False):
    y = np.log1p(np.clip(pd.to_numeric(train["hours_spent"], errors="coerce").values, LO, HI))
    ok = np.isfinite(y)
    train, y = train.loc[ok].reset_index(drop=True), y[ok]
    A, B = features(train, test)
    parts = {}
    for name, fn in MODELS.items():
        t = time.time()
        try:
            p = np.asarray(fn(A, B, y), dtype=float).ravel()
            if len(p) == len(B) and np.all(np.isfinite(p)):
                parts[name] = p
            elif verbose:
                log(f"{name}: bad output, dropped")
        except Exception as e:
            log(f"{name} failed ({type(e).__name__}: {e}) - dropped from the blend")
        if verbose:
            log(f"{name} done in {time.time() - t:.0f}s")
    if parts:
        w = np.array([WEIGHTS[n] for n in parts])
        blend = np.column_stack([parts[n] for n in parts]) @ (w / w.sum())
    else:
        blend = np.full(len(B), np.median(y))
    blend = specialist_blend(A, B, y, blend)
    cb = catboost_predict(A, B, y, t0, verbose)
    if cb is not None:
        parts["catboost"] = cb
        blend_cb = (1 - CATBOOST_WEIGHT) * blend + CATBOOST_WEIGHT * cb
    else:
        blend_cb = blend
    if return_parts:
        return blend, blend_cb, parts
    return blend_cb


def main():
    t0 = time.time()
    train = pd.read_csv(find("train.csv"), dtype={"project_id": str})
    test = pd.read_csv(find("test.csv"), dtype={"project_id": str})
    log(f"train {train.shape}, test {test.shape}")
    pred_log = fit_predict(train, test, t0)
    hours = np.clip(np.expm1(pred_log), LO, HI)
    out = pd.DataFrame({"project_id": test["project_id"].values, "hours_spent": np.round(hours, 3)})
    targets = {os.path.join(HERE, "predictions.csv"), os.path.join(cwd(), "predictions.csv")}
    for path in targets:
        try:
            out.to_csv(path, index=False)
            log(f"wrote {len(out)} predictions to {path}")
        except Exception as e:
            log(f"could not write {path}: {e}")
    log(f"finished in {time.time() - t0:.0f}s")


def cross_validate(k=5, seed=42):
    from sklearn.model_selection import StratifiedKFold

    t0 = time.time()
    train = pd.read_csv(find("train.csv"), dtype={"project_id": str})
    y = np.log1p(np.clip(train["hours_spent"].values, LO, HI))
    strata = train["hours_bucket"].fillna("missing").astype(str)
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    oof = np.full(len(y), np.nan)
    oof_parts = {}

    for i, (tr, va) in enumerate(splitter.split(train, strata), 1):
        a = train.iloc[tr].reset_index(drop=True)
        b = train.iloc[va].drop(columns=LABELS).reset_index(drop=True)
        blend, _, parts = fit_predict(a, b, time.time(), verbose=False, return_parts=True)
        oof[va] = blend
        for name, pred in parts.items():
            oof_parts.setdefault(name, np.full(len(y), np.nan))[va] = pred
        print(f"Fold {i}/{k}: RMSLE {rmse(blend, y[va]):.4f}", flush=True)

    print("\nMODEL RESULTS")
    for name, pred in oof_parts.items():
        valid = np.isfinite(pred)
        print(f"{name:12s} {rmse(pred[valid], y[valid]):.4f}")
    print(f"\nSTRATIFIED CV: {rmse(oof, y):.4f}")

    print("\nERROR BY TARGET BUCKET")
    for bucket in train["hours_bucket"].dropna().unique():
        mask = train["hours_bucket"].values == bucket
        print(f"{bucket:8s} n={mask.sum():4d} RMSLE={rmse(oof[mask], y[mask]):.4f}")

    print("\nPREDICTION BIAS BY BUCKET")
    actual_hours = np.expm1(y)
    predicted_hours = np.expm1(oof)
    for bucket in train["hours_bucket"].dropna().unique():
        mask = train["hours_bucket"].values == bucket
        actual, predicted = actual_hours[mask], predicted_hours[mask]
        print(
            f"{bucket:8s} actual_mean={actual.mean():8.2f} "
            f"pred_mean={predicted.mean():8.2f} "
            f"actual_median={np.median(actual):8.2f} "
            f"pred_median={np.median(predicted):8.2f} "
            f"bias={np.mean(predicted - actual):8.2f}"
        )
    print(f"\nRuntime: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if "--cv" in sys.argv:
        cross_validate()
    else:
        main()
