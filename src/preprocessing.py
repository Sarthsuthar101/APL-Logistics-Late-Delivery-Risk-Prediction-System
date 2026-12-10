"""Data Preprocessing & Feature Engineering for Late Delivery Risk Prediction.

Ensures strict leak-free pre-shipment feature engineering so operations teams
can predict late delivery risk *before* orders are shipped.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_generator import generate_supply_chain_dataset

TARGET_COL = "Late_delivery_risk"

LEAKAGE_AND_PII_COLS = {
    "Days for shipping (real)",
    "Delivery Status",
    "Late_delivery_risk",
    "Customer Fname",
    "Customer Lname",
    "Customer Street",
    "Customer Zipcode",
    "Customer Id",
    "Order Customer Id",
    "Category Id",
    "Department Id",
    "Product Name",
    "Customer City",
    "Customer State",
    "Customer Country",
    "Order City",
    "Order State",
    "Order Country",
}

NUMERIC_FEATURES = [
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Product Price",
    "Latitude",
    "Longitude",
    "shipping_pressure_index",
    "mode_risk_flag",
    "regional_congestion_index",
    "order_complexity_score",
    "discount_impact",
    "negative_profit_flag",
]

CATEGORICAL_FEATURES = [
    "Type",
    "Customer Segment",
    "Department Name",
    "Category Name",
    "Market",
    "Order Region",
    "Order Status",
    "Shipping Mode",
]

MODE_RISK_MAP = {
    "First Class": 3.0,
    "Second Class": 2.0,
    "Same Day": 1.0,
    "Standard Class": 0.0,
}


def load_raw_dataset(project_root: Path) -> Tuple[pd.DataFrame, Path]:
    """Load APL_Logistics.csv / DataCoSupplyChainDataset.csv if present, else synthetic dataset."""
    data_dir = project_root / "data"
    candidates = [
        project_root / "APL_Logistics.csv",
        data_dir / "APL_Logistics.csv",
        Path(r"d:\UN\APL_Logistics.csv"),
        data_dir / "DataCoSupplyChainDataset.csv",
        data_dir / "supply_chain_data.csv",
    ]
    for path in candidates:
        if path.exists():
            try:
                df = pd.read_csv(path, encoding="utf-8", low_memory=False)
            except UnicodeDecodeError:
                df = pd.read_csv(path, encoding="latin-1", low_memory=False)
            return df, path

    default_path = data_dir / "supply_chain_data.csv"
    df = generate_supply_chain_dataset(default_path)
    return df, default_path


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing/inconsistent values and standardize column types."""
    cleaned = df.copy()
    cleaned.columns = [c.strip() for c in cleaned.columns]

    if TARGET_COL in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COL])
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    base_num_cols = [
        "Days for shipment (scheduled)",
        "Benefit per order",
        "Sales per customer",
        "Order Item Discount",
        "Order Item Discount Rate",
        "Order Item Product Price",
        "Order Item Profit Ratio",
        "Order Item Quantity",
        "Sales",
        "Order Item Total",
        "Order Profit Per Order",
        "Product Price",
        "Latitude",
        "Longitude",
    ]
    for col in base_num_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            if cleaned[col].isna().any():
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).replace({"nan": "Unknown", "None": "Unknown"})

    return cleaned


def compute_regional_congestion_map(
    df_train: pd.DataFrame,
    smoothing: float = 20.0,
) -> Tuple[Dict[str, float], float]:
    """Compute smoothed target-encoded regional delay rate on training data only."""
    global_mean = float(df_train[TARGET_COL].mean())
    stats = df_train.groupby("Order Region")[TARGET_COL].agg(["count", "mean"])
    smoothed = (
        (stats["count"] * stats["mean"] + smoothing * global_mean)
        / (stats["count"] + smoothing)
    )
    return smoothed.to_dict(), global_mean


def engineer_features(
    df: pd.DataFrame,
    region_congestion_map: Optional[Dict[str, float]] = None,
    global_delay_mean: float = 0.5,
) -> pd.DataFrame:
    """Create pre-shipment predictive indicators safely for any compatible CSV."""
    feat = df.copy()

    def _num_series(col: str, default: float) -> pd.Series:
        if col in feat.columns:
            return pd.to_numeric(feat[col], errors="coerce").fillna(default)
        return pd.Series(default, index=feat.index, dtype=float)

    sched_days = _num_series("Days for shipment (scheduled)", 2.0).clip(lower=0.0)
    qty = _num_series("Order Item Quantity", 1.0).clip(lower=1.0)
    sales = _num_series("Sales", 100.0).clip(lower=0.01)
    discount = _num_series("Order Item Discount", 0.0).clip(lower=0.0)
    discount_rate = _num_series("Order Item Discount Rate", 0.0).clip(lower=0.0, upper=1.0)
    item_total = _num_series("Order Item Total", 100.0).clip(lower=0.0)
    profit = _num_series("Order Profit Per Order", 10.0)

    feat["Days for shipment (scheduled)"] = sched_days
    feat["Order Item Quantity"] = qty
    feat["Sales"] = sales
    feat["Order Item Discount"] = discount
    feat["Order Item Discount Rate"] = discount_rate
    feat["Order Item Total"] = item_total
    feat["Order Profit Per Order"] = profit

    if "Shipping Mode" not in feat.columns:
        feat["Shipping Mode"] = "Standard Class"
    if "Order Region" not in feat.columns:
        feat["Order Region"] = "Western Europe"
    if "Market" not in feat.columns:
        feat["Market"] = "Europe"
    if "Customer Segment" not in feat.columns:
        feat["Customer Segment"] = "Consumer"

    feat["shipping_pressure_index"] = qty / (sched_days + 0.5)
    feat["mode_risk_flag"] = feat["Shipping Mode"].map(MODE_RISK_MAP).fillna(1.0)

    if region_congestion_map is not None:
        feat["regional_congestion_index"] = (
            feat["Order Region"].map(region_congestion_map).fillna(global_delay_mean)
        )
    else:
        feat["regional_congestion_index"] = global_delay_mean

    feat["order_complexity_score"] = (
        0.45 * np.log1p(qty)
        + 0.35 * discount_rate * 4.0
        + 0.20 * np.log1p(item_total) / 6.0
    )

    feat["discount_impact"] = discount / sales
    feat["negative_profit_flag"] = (profit < 0).astype(float)

    return feat


def build_preprocessor(
    numeric_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for scaling & one-hot encoding."""
    num_cols = numeric_cols or NUMERIC_FEATURES
    cat_cols = categorical_cols or CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )


def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return available numeric and categorical feature columns present in df."""
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    return num_cols, cat_cols
