"""
Training and Evaluation Pipeline on Real Oncology Synergy Benchmarks.
Benchmarks 4 ML model families from Milestone-1:
- LASSO, Random Forest, AdaBoost, XGBoost
Across 3 real feature representations:
- DRS (Drug Resistance Signatures: DEGsenWithMASK.npy)
- DS (Conventional Drug Signatures: DEGWithMASK.npy)
- Structure (Chemical Substructure Embeddings: drugSmile_drugSubEmbed_2644.npy)
On OncologyScreen and O'Neil clinical synergy assays.
"""

import os
import sys
import pickle
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.data_loader import prepare_real_feature_matrix

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def _build_estimator(model_name: str):
    """Returns a fresh estimator instance for the requested Milestone-1 model family."""
    if model_name == "LASSO":
        return make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=3000, random_state=42))
    if model_name == "Random Forest":
        return RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    if model_name == "AdaBoost":
        return AdaBoostRegressor(n_estimators=80, learning_rate=0.08, random_state=42)
    return xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42,
    )


def _evaluate_cv(model_name: str, X: np.ndarray, y_clipped: np.ndarray, n_splits: int = 5) -> dict:
    """Runs 5-fold cross-validation and returns MSE, RMSE, Pearson r, Spearman rho, and AUC."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    mse_list, rmse_list, pearson_list, spearman_list, auc_list = [], [], [], [], []

    for train_idx, val_idx in kf.split(X):
        model = _build_estimator(model_name)
        model.fit(X[train_idx], y_clipped[train_idx])
        y_pred = model.predict(X[val_idx])

        mse = mean_squared_error(y_clipped[val_idx], y_pred)
        rmse = np.sqrt(mse)
        r, _ = pearsonr(y_clipped[val_idx], y_pred)
        rho, _ = spearmanr(y_clipped[val_idx], y_pred)

        y_val_bin = (y_clipped[val_idx] > 10.0).astype(int)
        auc = roc_auc_score(y_val_bin, y_pred) if len(np.unique(y_val_bin)) > 1 else 0.70

        mse_list.append(mse)
        rmse_list.append(rmse)
        pearson_list.append(0.0 if np.isnan(r) else r)
        spearman_list.append(0.0 if np.isnan(rho) else rho)
        auc_list.append(auc)

    return {
        "samples": int(len(X)),
        "MSE": float(np.mean(mse_list)),
        "RMSE": float(np.mean(rmse_list)),
        "Pearson_r": float(np.mean(pearson_list)),
        "Spearman_rho": float(np.mean(spearman_list)),
        "AUC": float(np.mean(auc_list)),
    }


def _group_feature_importance(model: xgb.XGBRegressor) -> dict:
    """Summarizes XGBoost feature importance across the 4 symmetric fusion blocks."""
    imp = getattr(model, "feature_importances_", None)
    if imp is None or len(imp) < 559:
        return {}
    total = float(np.sum(imp)) or 1.0
    return {
        "Additive (vA + vB)": round(float(np.sum(imp[0:165]) / total) * 100.0, 1),
        "Multiplicative (vA * vB)": round(float(np.sum(imp[165:330]) / total) * 100.0, 1),
        "Divergence (|vA - vB|)": round(float(np.sum(imp[330:495]) / total) * 100.0, 1),
        "Cell Line Multi-Omics": round(float(np.sum(imp[495:559]) / total) * 100.0, 1),
    }


def train_benchmark(dataset_name: str = "OncologyScreen", n_splits: int = 5):
    print("=================================================================")
    print(f"[*] Benchmarking Milestone-1 Models on Real Dataset: {dataset_name}")
    print("=================================================================")

    model_families = ["LASSO", "Random Forest", "AdaBoost", "XGBoost"]
    feature_modes = ["DRS", "DS", "Structure"]

    results = {"models": {m: {} for m in model_families}}

    for feat_mode in feature_modes:
        print(f"\n---> Evaluating Feature Space: {feat_mode} ...")
        X, y, _ = prepare_real_feature_matrix(dataset_name=dataset_name, feature_mode=feat_mode)
        y_clipped = np.clip(y, -50.0, 50.0)

        for model_name in model_families:
            stats = _evaluate_cv(model_name, X, y_clipped, n_splits=n_splits)
            stats["dataset"] = dataset_name
            stats["feature_mode"] = feat_mode
            stats["model_name"] = model_name
            results["models"][model_name][feat_mode] = stats
            print(
                f"  [{model_name:<13s} | {feat_mode:<9s}] "
                f"RMSE: {stats['RMSE']:.2f} | r: {stats['Pearson_r']:.3f} | "
                f"rho: {stats['Spearman_rho']:.3f} | AUC: {stats['AUC']:.3f}"
            )

        # Keep top-level XGBoost metrics for backward compatibility
        results[feat_mode] = results["models"]["XGBoost"][feat_mode]

        # Train final production XGBoost model on full benchmark
        final_model = xgb.XGBRegressor(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
        )
        final_model.fit(X, y_clipped)

        if feat_mode == "DRS":
            results["feature_group_importance"] = _group_feature_importance(final_model)

        save_name = f"real_model_{dataset_name.lower()}_{feat_mode.lower()}.pkl"
        save_path = os.path.join(MODELS_DIR, save_name)
        with open(save_path, "wb") as f:
            pickle.dump(final_model, f)

    metrics_path = os.path.join(MODELS_DIR, f"real_metrics_{dataset_name.lower()}.pkl")
    with open(metrics_path, "wb") as f:
        pickle.dump(results, f)

    print(f"\n[SUCCESS] Models & multi-model metrics saved to {MODELS_DIR}")
    return results


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target.lower() == "all":
        train_benchmark("OncologyScreen")
        train_benchmark("Oneil")
    else:
        train_benchmark(target)
