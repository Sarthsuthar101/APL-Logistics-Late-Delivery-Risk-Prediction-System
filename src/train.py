"""Training, Evaluation, and Risk Scoring Pipeline."""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.explainability import compute_global_feature_importance
from src.preprocessing import (
    TARGET_COL,
    build_preprocessor,
    clean_raw_dataframe,
    compute_regional_congestion_map,
    engineer_features,
    get_feature_columns,
    load_raw_dataset,
)


def resolve_models_dir(project_root: Path) -> Path:
    """Return a writable directory for model artifacts, with user-home/temp fallbacks."""
    candidates = [
        project_root / "models",
        Path.home() / "apl_logistics_models",
        Path(tempfile.gettempdir()) / "apl_logistics_models",
    ]
    for candidate in candidates:
        if (candidate / "best_model.joblib").exists():
            return candidate
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir()) / "apl_logistics_models"


def assign_risk_category(
    probability: float,
    medium_threshold: float = 0.35,
    high_threshold: float = 0.65,
) -> str:
    """Map late delivery probability (0-1) to operational risk category."""
    if probability >= high_threshold:
        return "High Risk"
    if probability >= medium_threshold:
        return "Medium Risk"
    return "Low Risk"


def _apply_smote_if_available(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, str]:
    """Apply SMOTE if class imbalance is notable and imblearn is installed."""
    pos_rate = float(np.mean(y_train))
    if 0.35 <= pos_rate <= 0.65:
        return X_train, y_train, "class_weight (balanced/natural)"

    try:
        from imblearn.over_sampling import SMOTE  # type: ignore

        smote = SMOTE(random_state=seed)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        return X_res, y_res, "SMOTE"
    except Exception:
        return X_train, y_train, "class_weight (fallback)"


def _get_models(seed: int = 42) -> Dict[str, Any]:
    """Instantiate baseline and advanced classifiers."""
    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        ),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore

        models["XGBoost"] = XGBClassifier(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    except Exception:
        models["Gradient Boosting"] = GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.08,
            max_depth=5,
            random_state=seed,
        )

    return models


def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    """Compute ROC-AUC, Precision, Recall, F1, and Confusion Matrix."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def run_training_pipeline(project_root: Path, seed: int = 42) -> Dict[str, Any]:
    """Execute full end-to-end training, evaluation, and artifact persistence."""
    df_raw, data_path = load_raw_dataset(project_root)
    df_clean = clean_raw_dataframe(df_raw)

    train_df, test_df = train_test_split(
        df_clean,
        test_size=0.20,
        stratify=df_clean[TARGET_COL],
        random_state=seed,
    )

    region_map, global_delay_mean = compute_regional_congestion_map(train_df)
    train_feat = engineer_features(train_df, region_map, global_delay_mean)
    test_feat = engineer_features(test_df, region_map, global_delay_mean)

    num_cols, cat_cols = get_feature_columns(train_feat)
    feature_cols = num_cols + cat_cols

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train = preprocessor.fit_transform(train_feat[feature_cols])
    y_train = train_feat[TARGET_COL].to_numpy()

    X_test = preprocessor.transform(test_feat[feature_cols])
    y_test = test_feat[TARGET_COL].to_numpy()

    X_train_bal, y_train_bal, imbalance_strategy = _apply_smote_if_available(X_train, y_train, seed)

    models = _get_models(seed)
    results: Dict[str, Dict[str, Any]] = {}
    trained_models: Dict[str, Any] = {}

    for name, clf in models.items():
        clf.fit(X_train_bal, y_train_bal)
        trained_models[name] = clf
        results[name] = evaluate_model(clf, X_test, y_test)

    best_model_name = max(results, key=lambda m: results[m]["roc_auc"])
    best_model = trained_models[best_model_name]

    df_imp = compute_global_feature_importance(best_model, preprocessor, top_n=20)

    full_feat = engineer_features(df_clean, region_map, global_delay_mean)
    X_full = preprocessor.transform(full_feat[feature_cols])
    full_probs = best_model.predict_proba(X_full)[:, 1]
    full_feat["late_delivery_probability"] = np.round(full_probs, 4)
    full_feat["risk_category"] = [assign_risk_category(p) for p in full_probs]

    models_dir = resolve_models_dir(project_root)
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, models_dir / "best_model.joblib")
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    full_feat.to_csv(models_dir / "scored_orders.csv", index=False)

    reference_means = {
        col: round(float(train_feat[col].mean()), 4)
        for col in num_cols
        if col in train_feat.columns
    }

    metadata = {
        "data_source": str(data_path),
        "total_records": int(len(df_clean)),
        "late_delivery_rate": round(float(df_clean[TARGET_COL].mean()), 4),
        "imbalance_strategy": imbalance_strategy,
        "best_model": best_model_name,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "region_congestion_map": {k: round(float(v), 4) for k, v in region_map.items()},
        "global_delay_mean": round(float(global_delay_mean), 4),
        "reference_means": reference_means,
        "metrics": results,
    }

    with open(models_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    df_imp.to_csv(models_dir / "feature_importance.csv", index=False)
    return metadata


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    summary = run_training_pipeline(root)
    print(f"Best Model: {summary['best_model']}")
    for model_name, m in summary["metrics"].items():
        print(
            f"  {model_name}: ROC-AUC={m['roc_auc']} | "
            f"Precision={m['precision']} | Recall={m['recall']} | F1={m['f1_score']}"
        )
