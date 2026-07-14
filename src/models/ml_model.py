"""
Strategy/ML Engine -- Model Training & Walk-Forward Prediction
==================================================================
Predicts next-period price direction (up/down) with a gradient-
boosted tree classifier (XGBoost, falling back to RandomForest if
xgboost isn't installed).

WHY WALK-FORWARD INSTEAD OF RANDOM K-FOLD CV:
Randomly shuffled folds would let the model train on rows from AFTER
the point it's being asked to predict -- a textbook case of data
leakage for time series. `sklearn.model_selection.TimeSeriesSplit`
only ever trains on the past relative to each validation fold.

WHY STITCH TOGETHER PER-FOLD PREDICTIONS INSTEAD OF ONE 80/20 SPLIT:
A single hold-out split only lets us backtest on the last slice of
history. Retraining on an expanding window and concatenating each
fold's out-of-sample predictions lets the backtest cover most of the
dataset while still guaranteeing the model never sees a row before
predicting on it.

Created by Het Suthar
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def _make_model(model_type: str, random_state: int):
    if model_type == "xgboost" and HAS_XGBOOST:
        return XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=random_state,
        )
    if model_type == "xgboost" and not HAS_XGBOOST:
        print("[ml_model] xgboost not installed -- falling back to RandomForestClassifier. "
              "Run `pip install xgboost` to use it.")
    return RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=20,
        random_state=random_state, n_jobs=-1,
    )


def walk_forward_predict(X: pd.DataFrame, y: pd.Series, cfg):
    """
    Returns (oos_proba, fold_metrics, last_model, last_scaler):
      oos_proba    -- out-of-sample P(up) for every row covered by a
                       validation fold (roughly the last n/(n+1) of
                       the data for TimeSeriesSplit(n_splits=n))
      fold_metrics -- per-fold accuracy/precision/recall/ROC-AUC, a
                       quick overfitting sanity check (metrics that
                       swing wildly fold-to-fold are a red flag)
      last_model / last_scaler -- the most recently trained fold's
                       model and scaler, handy for feature-importance
                       inspection or as a starting point for live use
    """
    tscv = TimeSeriesSplit(n_splits=cfg.n_splits)
    oos_proba = pd.Series(index=X.index, dtype=float)
    fold_rows = []
    model = scaler = None

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        scaler = StandardScaler().fit(X_train)  # fit on TRAIN fold only
        model = _make_model(cfg.model_type, cfg.random_state)
        model.fit(scaler.transform(X_train), y_train)

        proba = model.predict_proba(scaler.transform(X_val))[:, 1]
        oos_proba.iloc[val_idx] = proba
        preds = (proba > 0.5).astype(int)

        fold_rows.append({
            "fold": fold,
            "train_rows": len(train_idx),
            "val_rows": len(val_idx),
            "accuracy": accuracy_score(y_val, preds),
            "precision": precision_score(y_val, preds, zero_division=0),
            "recall": recall_score(y_val, preds, zero_division=0),
            "roc_auc": roc_auc_score(y_val, proba) if len(np.unique(y_val)) > 1 else np.nan,
        })

    return oos_proba.dropna(), pd.DataFrame(fold_rows), model, scaler


def feature_importance(model, feature_cols) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    return pd.Series(dtype=float)
