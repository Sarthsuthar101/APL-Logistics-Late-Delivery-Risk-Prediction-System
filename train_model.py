"""
End-to-end training script for APL Logistics Late Delivery Risk Prediction.

Usage:
    python train_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.modeling import (
    evaluate_model,
    extract_feature_importance,
    get_candidate_models,
)
from src.preprocessing import (
    assign_risk_category,
    build_preprocessor,
    load_dataset,
    prepare_features_and_target,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "APL_Logistics.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading dataset from {DATA_PATH}...")
    raw_df = load_dataset(DATA_PATH)
    print(f"Loaded {len(raw_df):,} rows and {raw_df.shape[1]} columns.")

    X, y = prepare_features_and_target(raw_df)
    print(f"Target distribution: Late=1 -> {int(y.sum()):,} ({y.mean():.2%}), On-Time=0 -> {int((1 - y).sum()):,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    print(f"Fitting preprocessing pipeline ({len(num_cols)} numerical, {len(cat_cols)} categorical)...")
    X_train_proc = preprocessor.fit_transform(X_train, y_train)
    X_test_proc = preprocessor.transform(X_test)

    feature_names = list(preprocessor.named_steps["features"].get_feature_names_out())

    models = get_candidate_models(y_train)
    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_proc, y_train)
        metrics = evaluate_model(model, X_test_proc, y_test)
        results[name] = metrics
        trained_models[name] = model
        print(
            f"  -> ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1_score']:.4f}"
        )

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = trained_models[best_name]
    print(f"\nSelected best model: {best_name} (ROC-AUC={results[best_name]['roc_auc']:.4f})")

    # Save model, preprocessor, and metrics
    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")
    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")

    imp_df = extract_feature_importance(best_model, feature_names)
    imp_df.to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)

    summary_payload = {
        "best_model": best_name,
        "dataset_rows": int(len(raw_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "late_rate": round(float(y.mean()), 4),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "models": results,
    }
    (ARTIFACTS_DIR / "model_metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Pre-score a representative sample (or full test set) for instant dashboard loading
    X_all_proc = preprocessor.transform(X)
    all_probs = best_model.predict_proba(X_all_proc)[:, 1]

    scored_df = X.copy()
    scored_df["Actual_Late_Delivery_Risk"] = y.values
    scored_df["Late_Delivery_Probability"] = np.round(all_probs, 4)
    scored_df["Risk_Category"] = [assign_risk_category(p) for p in all_probs]

    # Retain helpful display identifiers from raw_df if available
    for id_col in ("Order Customer Id", "Customer City", "Order City", "Product Name"):
        if id_col in raw_df.columns:
            scored_df[id_col] = raw_df.loc[X.index, id_col].values

    scored_df.to_parquet(ARTIFACTS_DIR / "scored_orders.parquet", index=False)
    print(f"Saved all artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
