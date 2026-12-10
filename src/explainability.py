"""Model Explainability & Per-Order Risk Driver Attribution."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

_SHAP_EXPLAINER_CACHE: Dict[int, Any] = {}


def get_feature_names_from_preprocessor(preprocessor: Any) -> List[str]:
    """Extract readable feature names from a fitted ColumnTransformer."""
    try:
        names = preprocessor.get_feature_names_out()
        return [n.replace("num__", "").replace("cat__", "") for n in names]
    except Exception:
        return []


def compute_global_feature_importance(
    model: Any,
    preprocessor: Any,
    top_n: int = 20,
) -> pd.DataFrame:
    """Extract global feature importance from tree or linear models."""
    feature_names = get_feature_names_from_preprocessor(preprocessor)

    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw_imp = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    if len(feature_names) != len(raw_imp):
        feature_names = [f"feature_{i}" for i in range(len(raw_imp))]

    df_imp = pd.DataFrame({"feature": feature_names, "importance": raw_imp})
    total = df_imp["importance"].sum()
    if total > 0:
        df_imp["importance_pct"] = (df_imp["importance"] / total) * 100.0
    else:
        df_imp["importance_pct"] = 0.0

    return df_imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def _format_feature_label(raw_name: str, row: pd.Series) -> str:
    """Convert an encoded feature name into an operations-friendly label."""
    for cat_col in [
        "Shipping Mode",
        "Order Region",
        "Market",
        "Order Status",
        "Customer Segment",
        "Category Name",
        "Department Name",
        "Type",
    ]:
        prefix = f"{cat_col}_"
        if raw_name.startswith(prefix):
            val = raw_name[len(prefix) :]
            return f"{cat_col}: {val}"

    if raw_name in row.index:
        val = row[raw_name]
        if isinstance(val, (int, float, np.number)):
            return f"{raw_name} ({val:.2f})"
        return f"{raw_name}: {val}"
    return raw_name


def explain_single_order(
    model: Any,
    preprocessor: Any,
    order_features_df: pd.DataFrame,
    reference_means: Dict[str, float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Compute top contributing risk factors for a single order."""
    X_trans = preprocessor.transform(order_features_df)
    feature_names = get_feature_names_from_preprocessor(preprocessor)
    row = order_features_df.iloc[0]

    contributions: np.ndarray | None = None

    try:
        import shap  # type: ignore

        if hasattr(model, "feature_importances_"):
            model_key = id(model)
            explainer = _SHAP_EXPLAINER_CACHE.get(model_key)
            if explainer is None:
                explainer = shap.TreeExplainer(model)
                _SHAP_EXPLAINER_CACHE[model_key] = explainer
            shap_vals = explainer.shap_values(X_trans)
            if isinstance(shap_vals, list):
                contributions = np.asarray(shap_vals[1][0], dtype=float)
            elif getattr(shap_vals, "ndim", 0) == 3:
                contributions = np.asarray(shap_vals[0, :, 1], dtype=float)
            else:
                contributions = np.asarray(shap_vals[0], dtype=float)
        elif hasattr(model, "coef_"):
            contributions = np.asarray(model.coef_[0], dtype=float) * np.asarray(X_trans[0], dtype=float)
    except Exception:
        contributions = None

    if contributions is None:
        if hasattr(model, "coef_"):
            contributions = np.asarray(model.coef_[0], dtype=float) * np.asarray(X_trans[0], dtype=float)
        else:
            base_prob = float(model.predict_proba(X_trans)[0, 1])
            n_feats = X_trans.shape[1]
            contributions = np.zeros(n_feats, dtype=float)
            for idx in range(n_feats):
                if X_trans[0, idx] == 0:
                    continue
                perturbed = X_trans.copy()
                perturbed[0, idx] = 0.0
                new_prob = float(model.predict_proba(perturbed)[0, 1])
                contributions[idx] = base_prob - new_prob

    if len(feature_names) != len(contributions):
        feature_names = [f"feature_{i}" for i in range(len(contributions))]

    items: List[Tuple[str, float]] = []
    for name, val in zip(feature_names, contributions):
        if abs(val) < 1e-6:
            continue
        items.append((name, float(val)))

    items.sort(key=lambda x: abs(x[1]), reverse=True)

    explanations: List[Dict[str, Any]] = []
    for raw_name, score in items[:top_k]:
        explanations.append({
            "factor": _format_feature_label(raw_name, row),
            "impact_score": round(score, 4),
            "direction": "Increases Risk" if score > 0 else "Reduces Risk",
        })

    if not explanations:
        for col in ["Shipping Mode", "Order Region", "shipping_pressure_index", "regional_congestion_index"]:
            if col in row.index:
                ref = reference_means.get(col)
                explanations.append({
                    "factor": _format_feature_label(col, row),
                    "impact_score": 0.0,
                    "direction": f"Baseline Reference ({ref:.2f})" if isinstance(ref, float) else "Key Context",
                })

    return explanations
