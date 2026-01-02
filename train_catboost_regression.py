# train_catboost_regression.py
"""
Pipeline CatBoost pour RÉGRESSION : prédire grades_max.
Entrée attendue : ./climber/climber_df.csv
Sorties :
 - modèle enregistré : ./models/catboost_regressor.cbm
 - diagnostics et graphes : ./output/
 - predictions CSV : ./output/predictions.csv
"""

import os
import warnings
warnings.filterwarnings("ignore")

import time
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from catboost import CatBoostRegressor, Pool
import shap

# ----------------- CONFIG -----------------
RANDOM_STATE = 42
DATA_PATH = Path("./climber/climber"
""
".csv")
MODEL_DIR = Path("./models")
OUTPUT_DIR = Path("./output")

# CatBoost default-ish params (good baseline)
DEFAULT_PARAMS = {
    "iterations": 3000,
    "learning_rate": 0.03,
    "depth": 7,
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "random_seed": RANDOM_STATE,
    "early_stopping_rounds": 100,
    "verbose": 200,
    # "task_type": "GPU"  # uncomment if you have GPU and built CatBoost with GPU
}

# create dirs
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------- HELPERS -----------------
def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from {path}")
    return df

def validate_target(df, target_col="grades_max"):
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' absente du fichier.")
    if df[target_col].isnull().all():
        raise ValueError("La colonne target est entièrement nulle.")
    print(f"Target '{target_col}' : min={df[target_col].min()}, max={df[target_col].max()}, mean={df[target_col].mean():.2f}")

def prepare_features(df, drop_cols=None, target_col="grades_max"):
    """
    Nettoyage léger :
     - supp prime rows triviales,
     - convertit types,
     - identifie features numériques et catégorielles.
    Retour: X (DataFrame), y (Series), cat_features (list of names)
    """
    df = df.copy()
    # drop user identifier if present (ne pas utiliser user_id comme feature)
    if drop_cols is None:
        drop_cols = ["user_id"]
    for c in drop_cols:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    # Ensure target numeric
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    # Basic type fixes: 'sex' as categorical if present
    if "sex" in df.columns:
        # ensure it's int-like or category
        df["sex"] = pd.to_numeric(df["sex"], errors="coerce").astype("Int64")

    # Optionally drop rows with no target
    n_before = len(df)
    df = df[~df[target_col].isnull()].reset_index(drop=True)
    n_after = len(df)
    if n_before != n_after:
        print(f"Dropping {n_before - n_after} rows with null target.")

    # Identify categorical features for CatBoost:
    cat_features = []
    for col in df.columns:
        if col == target_col:
            continue
        # treat low-cardinality int-like as categorical (e.g., sex)
        if str(df[col].dtype).startswith("int") and df[col].nunique() <= 20:
            # keep as categorical if it's truly categorical (like sex)
            if col in ["sex"]:
                cat_features.append(col)
        # explicitly treat object / string columns as categorical
        if df[col].dtype == "object" or str(df[col].dtype).startswith("category"):
            cat_features.append(col)

    # Separate X,y
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()

    print(f"Identified {len(cat_features)} categorical features: {cat_features}")
    print(f"Numerical features count: {len([c for c in X.columns if c not in cat_features])}")
    return X, y, cat_features

def train_val_test_split_stratified_regression(X, y, test_size=0.2, val_size=0.2, n_bins=10, random_state=RANDOM_STATE):
    """
    For regression, create stratified split by binning target into n_bins quantiles.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    # create bins using qcut if possible (quantile bins)
    try:
        y_binned, bins = pd.qcut(y, q=n_bins, duplicates='drop', retbins=True, labels=False)
    except Exception:
        # fallback to cut (equal width)
        y_binned, bins = pd.cut(y, bins=n_bins, retbins=True, labels=False)
    # first split train / temp
    X_train, X_temp, y_train, y_temp, yb_train, yb_temp = train_test_split(
        X, y, y_binned, test_size=(test_size + val_size), random_state=random_state, stratify=y_binned
    )
    # then split temp into val/test proportionally
    val_frac = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1 - val_frac, random_state=random_state, stratify=yb_temp
    )
    print("Train/Val/Test sizes:", len(X_train), len(X_val), len(X_test))
    return X_train, X_val, X_test, y_train, y_val, y_test

# ----------------- MAIN PIPELINE -----------------
def run_pipeline(data_path=DATA_PATH, target_col="grades_max", do_scale=False):
    # 1) Load
    df = load_data(data_path)
    validate_target(df, target_col)

    # 2) Prepare features
    X, y, cat_features = prepare_features(df, drop_cols=["user_id"], target_col=target_col)

    # 3) Imputation for numeric features: median
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    # remove categorical represented as ints (like sex) from numeric list
    numeric_cols = [c for c in numeric_cols if c not in cat_features]
    num_imputer = SimpleImputer(strategy="median")
    if numeric_cols:
        X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])
    # For categorical (like sex), fill missing with mode
    for c in cat_features:
        if X[c].isnull().any():
            mode = X[c].mode(dropna=True)
            fill_val = mode[0] if len(mode) > 0 else 0
            X[c] = X[c].fillna(fill_val)

    # 4) Optional scaling (CatBoost doesn't require it, keep off by default)
    if do_scale and numeric_cols:
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
        # save scaler
        joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")
        print("Saved scaler to output/")

    # 5) Split train/val/test (stratified by bins of target to keep same target distribution)
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split_stratified_regression(
        X, y, test_size=0.2, val_size=0.2, n_bins=10
    )

    # 6) Prepare CatBoost Pools (they take pandas DataFrame + categorical features)
    cat_features_in_pool = [c for c in cat_features if c in X_train.columns]
    train_pool = Pool(X_train, y_train, cat_features=cat_features_in_pool)
    val_pool = Pool(X_val, y_val, cat_features=cat_features_in_pool)
    test_pool = Pool(X_test, y_test, cat_features=cat_features_in_pool)

    # 7) Train CatBoostRegressor
    model = CatBoostRegressor(**DEFAULT_PARAMS)
    print("Training CatBoostRegressor with params:", DEFAULT_PARAMS)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    # 8) Predict on test set
    y_pred = model.predict(X_test)
    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5    
    r2 = r2_score(y_test, y_pred)
    print(f"TEST metrics -> MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}")

    # Save predictions
    preds_df = X_test.copy()
    preds_df["y_true"] = y_test.values
    preds_df["y_pred"] = y_pred
    preds_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    print("Saved predictions to output/predictions.csv")

    # 9) Feature importance (gain)
    try:
        fi = model.get_feature_importance(train_pool, type="FeatureImportance")
        feat_names = X_train.columns.tolist()
        fi_df = pd.DataFrame({"feature": feat_names, "importance": fi}).sort_values("importance", ascending=False)
        fi_df.to_csv(OUTPUT_DIR / "feature_importances.csv", index=False)
        print("Saved feature importances to output/feature_importances.csv")
        # plot top features
        plt.figure(figsize=(8,6))
        sns.barplot(x="importance", y="feature", data=fi_df.head(20))
        plt.title("Feature importances (CatBoost - gain)")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
        plt.close()
    except Exception as e:
        print("Could not compute feature importances:", e)

    # 10) SHAP explainability (sample to speed up)
    try:
        explainer = shap.TreeExplainer(model)
        # use a small sample from train for speed and to avoid huge memory
        sample_for_shap = X_train.sample(min(200, len(X_train)), random_state=RANDOM_STATE)
        shap_values = explainer.shap_values(sample_for_shap)
        # summary plot (save as image)
        shap.summary_plot(shap_values, sample_for_shap, show=False)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=150)
        plt.close()
        print("Saved SHAP summary to output/shap_summary.png")
    except Exception as e:
        print("SHAP explanation failed:", e)

    # 11) Save model
    model_path = MODEL_DIR / "catboost_regressor.cbm"
    model.save_model(str(model_path))
    print(f"Saved CatBoost model to {model_path}")

    # 12) Save training metadata
    meta = {
        "params": DEFAULT_PARAMS,
        "random_state": RANDOM_STATE,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "metrics": {"mae": mae, "rmse": rmse, "r2": r2}
    }
    with open(OUTPUT_DIR / "training_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved training metadata to output/training_metadata.json")

    return model, (X_train, X_val, X_test, y_train, y_val, y_test)


if __name__ == "__main__":
    start = time.time()
    model, splits = run_pipeline()
    print("Done in %.1f seconds" % (time.time() - start))
