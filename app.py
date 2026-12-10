"""APL Logistics — Real-Time Late Delivery Risk Prediction Dashboard.

Dark-theme executive cockpit matching the APL Logistics (KWE Group)
design: Overview, Risk Prediction, Region Analysis, Shipping Analysis,
High-Risk Orders, Model Insights, and About.
"""

import io
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.explainability import explain_single_order
from src.preprocessing import clean_raw_dataframe, engineer_features, get_feature_columns
from src.train import assign_risk_category, resolve_models_dir, run_training_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = resolve_models_dir(PROJECT_ROOT)

st.set_page_config(
    page_title="APL Logistics | Late Delivery Risk Prediction",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #10254A 0%, #070F22 55%, #050A18 100%);
        color: #E8EFFA;
    }
    section[data-testid="stSidebar"] {
        background: radial-gradient(circle at 85% 8%, rgba(37, 99, 235, 0.28) 0%, #07122D 40%, #040B1C 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.28);
        box-shadow: inset -1px 0 18px rgba(37, 99, 235, 0.15);
    }
    /* Sidebar Nav Buttons */
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
        background: rgba(13, 28, 62, 0.45);
        color: #DCE8FA;
        border: 1px solid rgba(82, 145, 255, 0.12);
        border-radius: 10px;
        padding: 8px 12px;
        text-align: left;
        justify-content: space-between;
        font-size: 0.90rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
        background: rgba(37, 99, 235, 0.28);
        border-color: rgba(56, 189, 248, 0.55);
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(90deg, #1D4ED8 0%, #1E40AF 70%, rgba(30, 64, 175, 0.55) 100%);
        border: 1px solid rgba(96, 165, 250, 0.65);
        border-left: 4px solid #38BDF8;
        color: #FFFFFF;
        font-weight: 600;
        box-shadow: 0 0 16px rgba(37, 99, 235, 0.45);
    }
    .block-container { padding-top: 1.1rem; padding-bottom: 1.5rem; max-width: 100%; }
    .apl-header {
        background: linear-gradient(90deg, rgba(16, 36, 76, 0.92), rgba(10, 22, 48, 0.92));
        border: 1px solid rgba(82, 145, 255, 0.25);
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .apl-title { font-size: 1.55rem; font-weight: 700; color: #FFFFFF; margin: 0; letter-spacing: -0.01em; }
    .apl-title span { color: #5DA8FF; }
    .apl-subtitle { font-size: 0.92rem; color: #A9C1E8; margin: 3px 0 0 0; }
    .apl-badge {
        background: rgba(25, 55, 109, 0.75);
        border: 1px solid rgba(93, 168, 255, 0.35);
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.78rem;
        color: #D7E6FF;
        margin-left: 8px;
        display: inline-block;
    }
    .kpi-card {
        background: linear-gradient(145deg, rgba(18, 36, 72, 0.9), rgba(10, 20, 42, 0.95));
        border-radius: 14px;
        padding: 16px 18px;
        border: 1px solid rgba(82, 145, 255, 0.22);
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.3);
        position: relative;
        overflow: hidden;
    }
    .kpi-blue { border-bottom: 3px solid #3B82F6; }
    .kpi-red { border-bottom: 3px solid #EF4444; }
    .kpi-green { border-bottom: 3px solid #10B981; }
    .kpi-purple { border-bottom: 3px solid #8B5CF6; }
    .kpi-label { font-size: 0.85rem; color: #9FB5D9; font-weight: 500; margin-bottom: 4px; }
    .kpi-value { font-size: 1.85rem; font-weight: 700; color: #FFFFFF; line-height: 1.15; }
    .kpi-delta-pos { font-size: 0.85rem; color: #34D399; font-weight: 600; margin-left: 8px; }
    .kpi-delta-neg { font-size: 0.85rem; color: #F87171; font-weight: 600; margin-left: 8px; }
    .kpi-delta-warn { font-size: 0.85rem; color: #FBBF24; font-weight: 600; margin-left: 8px; }
    .panel-card {
        background: linear-gradient(155deg, rgba(15, 31, 64, 0.88), rgba(9, 18, 38, 0.94));
        border: 1px solid rgba(82, 145, 255, 0.2);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
    }
    .panel-title { font-size: 1.02rem; font-weight: 600; color: #E6F0FF; margin-bottom: 8px; }
    .badge-high { background: rgba(239, 68, 68, 0.22); color: #FCA5A5; border: 1px solid #EF4444; padding: 2px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
    .badge-medium { background: rgba(245, 158, 11, 0.22); color: #FCD34D; border: 1px solid #F59E0B; padding: 2px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
    .badge-low { background: rgba(16, 185, 129, 0.22); color: #6EE7B7; border: 1px solid #10B981; padding: 2px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
    .pred-box-high { background: linear-gradient(135deg, rgba(127, 29, 29, 0.45), rgba(30, 20, 40, 0.85)); border: 1px solid rgba(239, 68, 68, 0.55); border-radius: 12px; padding: 14px; }
    .pred-box-med { background: linear-gradient(135deg, rgba(120, 53, 15, 0.45), rgba(30, 25, 35, 0.85)); border: 1px solid rgba(245, 158, 11, 0.55); border-radius: 12px; padding: 14px; }
    .pred-box-low { background: linear-gradient(135deg, rgba(6, 78, 59, 0.45), rgba(15, 30, 45, 0.85)); border: 1px solid rgba(16, 185, 129, 0.55); border-radius: 12px; padding: 14px; }
    .apl-footer { border-top: 1px solid rgba(82, 145, 255, 0.2); margin-top: 14px; padding-top: 10px; display: flex; justify-content: space-between; font-size: 0.8rem; color: #8CA6D0; }

    /* Responsive Mobile Layout */
    @media (max-width: 768px) {
        .apl-header { flex-direction: column; align-items: flex-start; gap: 8px; padding: 12px; }
        .apl-title { font-size: 1.15rem; }
        .apl-footer { flex-direction: column; gap: 4px; }
        div[data-testid="stHorizontalBlock"] { flex-direction: column !important; }
        div[data-testid="column"] { width: 100% !important; flex: 1 1 100% !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading & training ML artifacts on APL_Logistics.csv...")
def load_artifacts() -> Dict[str, Any]:
    models_dir = resolve_models_dir(PROJECT_ROOT)
    if not (models_dir / "best_model.joblib").exists():
        run_training_pipeline(PROJECT_ROOT)
        models_dir = resolve_models_dir(PROJECT_ROOT)

    model = joblib.load(models_dir / "best_model.joblib")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    with open(models_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    pkl_path = models_dir / "scored_orders.pkl"
    csv_path = models_dir / "scored_orders.csv"
    if pkl_path.exists() and pkl_path.stat().st_mtime >= csv_path.stat().st_mtime:
        scored_df = pd.read_pickle(pkl_path)
    else:
        scored_df = pd.read_csv(csv_path, low_memory=False)
        try:
            scored_df.to_pickle(pkl_path)
        except OSError:
            pass
    feat_imp_df = pd.read_csv(models_dir / "feature_importance.csv")
    return {
        "model": model,
        "preprocessor": preprocessor,
        "metadata": metadata,
        "scored_df": scored_df,
        "feat_imp_df": feat_imp_df,
    }


def _simulate_live_order(
    model: Any,
    preprocessor: Any,
    metadata: Dict[str, Any],
    high_threshold: float,
    medium_threshold: float,
) -> Dict[str, Any]:
    """Generate and score one realistic pre-shipment order in-process."""
    rng = np.random.default_rng()
    mode = str(rng.choice(["First Class", "Second Class", "Standard Class", "Same Day"], p=[0.25, 0.25, 0.40, 0.10]))
    sched = {"First Class": 1.0, "Second Class": 2.0, "Standard Class": 4.0, "Same Day": 0.0}[mode]
    market_regions = [
        ("Europe", "Western Europe", "Germany"),
        ("Europe", "Northern Europe", "United Kingdom"),
        ("Europe", "Southern Europe", "France"),
        ("LATAM", "South America", "Brazil"),
        ("LATAM", "Central America", "Mexico"),
        ("Pacific Asia", "South Asia", "India"),
        ("Pacific Asia", "Eastern Asia", "China"),
        ("Pacific Asia", "Oceania", "Australia"),
        ("Pacific Asia", "Eastern Asia", "Japan"),
        ("USCA", "West of USA", "United States"),
        ("Africa", "North Africa", "Egypt"),
        ("Africa", "Southern Africa", "South Africa"),
    ]
    mkt, reg, country = market_regions[int(rng.integers(0, len(market_regions)))]
    qty = int(rng.choice([1, 2, 3, 4, 5]))
    price = float(np.round(rng.uniform(40.0, 380.0), 2))
    disc_r = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20]))
    sales = round(price * qty, 2)
    raw = pd.DataFrame([{
        "Type": str(rng.choice(["DEBIT", "TRANSFER", "PAYMENT", "CASH"])),
        "Days for shipment (scheduled)": sched,
        "Benefit per order": round(sales * 0.15, 2),
        "Sales per customer": round(sales * 2.1, 2),
        "Category Name": str(rng.choice(["Cleats", "Men's Footwear", "Women's Apparel", "Camping & Hiking"])),
        "Customer Segment": str(rng.choice(["Consumer", "Corporate", "Home Office"])),
        "Department Name": str(rng.choice(["Fitness", "Apparel", "Outdoors"])),
        "Latitude": metadata["reference_means"].get("Latitude", 20.0),
        "Longitude": metadata["reference_means"].get("Longitude", 0.0),
        "Market": mkt,
        "Order Country": country,
        "Order Item Discount": round(sales * disc_r, 2),
        "Order Item Discount Rate": disc_r,
        "Order Item Product Price": price,
        "Order Item Profit Ratio": 0.15,
        "Order Item Quantity": qty,
        "Sales": sales,
        "Order Item Total": round(sales * (1 - disc_r), 2),
        "Order Profit Per Order": round(sales * 0.15, 2),
        "Order Region": reg,
        "Order Status": str(rng.choice(["PROCESSING", "PENDING", "ON_HOLD", "COMPLETE"])),
        "Product Price": price,
        "Shipping Mode": mode,
    }])
    feat = engineer_features(raw, metadata["region_congestion_map"], metadata["global_delay_mean"])
    for col in metadata["numeric_features"]:
        if col not in feat.columns:
            feat[col] = metadata["reference_means"].get(col, 0.0)
    for col in metadata["categorical_features"]:
        if col not in feat.columns:
            feat[col] = "Unknown"
    feat_cols = metadata["numeric_features"] + metadata["categorical_features"]
    prob = float(model.predict_proba(preprocessor.transform(feat[feat_cols]))[0, 1])
    rcat = assign_risk_category(prob, medium_threshold=medium_threshold, high_threshold=high_threshold)
    actual_late = int(rng.uniform(0.0, 1.0) < prob)
    seq = st.session_state.get("live_seq", 20000) + 1
    st.session_state["live_seq"] = seq
    return {
        "order_id": f"ORD-LIVE-{seq}",
        "Order Id": seq,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "Customer Fname": "Live",
        "Customer Lname": f"Order {seq}",
        "Shipping Mode": mode,
        "Order Region": reg,
        "Market": mkt,
        "Order Country": country,
        "Customer Segment": str(raw["Customer Segment"].iloc[0]),
        "Order Status": str(raw["Order Status"].iloc[0]),
        "Days for shipment (scheduled)": sched,
        "Order Item Quantity": qty,
        "Sales": sales,
        "late_delivery_probability": round(prob, 4),
        "risk_category": rcat,
        "Late_delivery_risk": actual_late,
        "shipping_pressure_index": round(float(feat["shipping_pressure_index"].iloc[0]), 4),
        "regional_congestion_index": round(float(feat["regional_congestion_index"].iloc[0]), 4),
        "recommended_action": recommend_action(feat.iloc[0]),
    }


def _compute_dynamic_imp_and_metrics(
    live_df: pd.DataFrame,
    metadata: Dict[str, Any],
    fallback_imp_df: pd.DataFrame,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Recompute Feature Importance & Model Performance on live stream window."""
    imp_df = fallback_imp_df
    if len(live_df) >= 4:
        target_s = live_df["late_delivery_probability"]
        rows = []
        for col in ["shipping_pressure_index", "regional_congestion_index", "Days for shipment (scheduled)", "Order Item Quantity", "Sales"]:
            if col in live_df.columns:
                s = pd.to_numeric(live_df[col], errors="coerce")
                if s.std() and s.std() > 0:
                    c = abs(float(s.corr(target_s)))
                    if not np.isnan(c):
                        rows.append({"feature": col, "importance": c})
        if rows:
            imp_df = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
            tot = imp_df["importance"].sum()
            imp_df["importance_pct"] = (imp_df["importance"] / tot) * 100.0 if tot > 0 else 20.0

    out_meta = metadata
    if len(live_df) >= 6 and "Late_delivery_risk" in live_df.columns and live_df["Late_delivery_risk"].nunique() > 1:
        from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
        y_t = live_df["Late_delivery_risk"].astype(int).to_numpy()
        y_p = live_df["late_delivery_probability"].to_numpy()
        y_pred = (y_p >= 0.5).astype(int)
        live_m = {
            "roc_auc": round(float(roc_auc_score(y_t, y_p)), 4),
            "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_t, y_pred, zero_division=0)), 4),
        }
        out_meta = {**metadata, "metrics": {**metadata["metrics"], metadata["best_model"]: live_m}}
    return imp_df, out_meta


def _set_view_mode(mode: str) -> None:
    st.session_state["view_mode"] = mode


def _set_active_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


@st.cache_data(show_spinner=False)
def get_dropdown_options(cache_key: str, _df: pd.DataFrame) -> Dict[str, list]:
    """Compute sorted unique dropdown values once per dataset."""
    cols = [
        "Shipping Mode",
        "Market",
        "Customer Segment",
        "Order Region",
        "Order Status",
        "Type",
        "Department Name",
        "Category Name",
    ]
    return {
        c: sorted(_df[c].dropna().unique().tolist()) if c in _df.columns else []
        for c in cols
    }


def recommend_action(row: pd.Series) -> str:
    if str(row.get("Order Status", "")) in {"ON_HOLD", "PENDING_PAYMENT"}:
        return "Resolve Hold & Expedite"
    if str(row.get("Shipping Mode", "")) in {"First Class", "Second Class"}:
        return "Prioritize Shipping"
    if float(row.get("shipping_pressure_index", 0.0)) >= 1.5:
        return "Check Carrier / Split"
    if float(row.get("regional_congestion_index", 0.0)) >= 0.45:
        return "Reroute if Needed"
    return "Monitor Shipment"


def render_gauge_svg(title: str, value: float, color: str) -> str:
    """Instant, zero-lag SVG circular progress ring for Model Performance."""
    pct = max(0.0, min(1.0, float(value)))
    radius = 36
    circumference = 2 * 3.14159 * radius
    dash_offset = circumference * (1.0 - pct)
    return (
        f'<div style="text-align:center;padding:4px 0;">'
        f'<svg viewBox="0 0 96 96" style="width:88px;height:88px;">'
        f'<circle cx="48" cy="48" r="{radius}" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="8"/>'
        f'<circle cx="48" cy="48" r="{radius}" fill="none" stroke="{color}" stroke-width="8" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{dash_offset:.2f}" transform="rotate(-90 48 48)"/>'
        f'<text x="48" y="46" text-anchor="middle" fill="#FFFFFF" font-size="16" font-weight="700">{value:.2f}</text>'
        f'<text x="48" y="61" text-anchor="middle" fill="#A9C1E8" font-size="9.5">{title}</text>'
        f'</svg></div>'
    )


def build_trend_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in df.columns and len(df) <= 200:
        live_t = df.iloc[:10].iloc[::-1].copy()
        return pd.DataFrame({
            "Period": live_t["timestamp"].astype(str).tolist(),
            "Late Rate": live_t["late_delivery_probability"].astype(float).tolist(),
        })
    target_col = "Late_delivery_risk" if "Late_delivery_risk" in df.columns else "late_delivery_probability"
    # Evenly stride-sample large dataframes so pd.to_datetime runs in <50ms
    sample_df = df.iloc[:: max(1, len(df) // 12000)] if len(df) > 12000 else df
    date_candidates = [c for c in sample_df.columns if "date" in c.lower()]
    for col in date_candidates:
        parsed = pd.to_datetime(sample_df[col], errors="coerce")
        if parsed.notna().sum() > 50:
            temp = sample_df.loc[parsed.notna()].copy()
            temp["_period"] = parsed.loc[parsed.notna()].dt.to_period("M").astype(str)
            trend = temp.groupby("_period", as_index=False)[target_col].mean().sort_values("_period").tail(8)
            trend.columns = ["Period", "Late Rate"]
            return trend

    labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    bins = np.array_split(df.index.to_numpy(), len(labels))
    rows = []
    for lbl, idx in zip(labels, bins):
        if len(idx) > 0:
            rows.append({"Period": lbl, "Late Rate": float(df.loc[idx, "late_delivery_probability"].mean())})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_overview_aggregates(
    cache_key: str,
    _filtered: pd.DataFrame,
    high_threshold: float,
    medium_threshold: float,
) -> Dict[str, Any]:
    """Pre-aggregate all Overview metrics & chart tables once per filter state."""
    total_orders = len(_filtered)
    probs = _filtered["late_delivery_probability"].to_numpy()
    if "Late_delivery_risk" in _filtered.columns:
        late_count = int(_filtered["Late_delivery_risk"].sum())
    else:
        late_count = int((probs >= 0.5).sum())
    late_rate = (late_count / total_orders) * 100.0 if total_orders else 0.0

    high_mask = probs >= high_threshold
    med_mask = (probs >= medium_threshold) & (~high_mask)
    high_count = int(high_mask.sum())
    med_count = int(med_mask.sum())
    low_count = total_orders - high_count - med_count
    high_pct = (high_count / total_orders) * 100.0 if total_orders else 0.0
    avg_prob = float(probs.mean()) if total_orders else 0.0

    cat_counts = pd.DataFrame({
        "Risk": ["Low Risk", "Medium Risk", "High Risk"],
        "Count": [low_count, med_count, high_count],
    })
    trend_df = build_trend_dataframe(_filtered)
    country_col = "Order Country" if "Order Country" in _filtered.columns else "Order Region"
    geo_df = (
        _filtered.groupby(country_col, as_index=False)["late_delivery_probability"]
        .mean()
        .rename(columns={country_col: "Location", "late_delivery_probability": "Risk"})
    )
    mode_df = (
        _filtered.groupby("Shipping Mode", as_index=False)["late_delivery_probability"]
        .mean()
        .sort_values("late_delivery_probability", ascending=False)
    )
    mode_df["pct"] = mode_df["late_delivery_probability"] * 100.0
    sample_orders = _filtered.nlargest(50, "late_delivery_probability").reset_index(drop=True)
    top_actions = _filtered.nlargest(5, ["late_delivery_probability", "Sales"]).copy()
    top_reg = _filtered.groupby("Order Region")["late_delivery_probability"].mean().idxmax() if total_orders else "N/A"

    return {
        "total_orders": total_orders,
        "late_count": late_count,
        "late_rate": late_rate,
        "high_count": high_count,
        "high_pct": high_pct,
        "avg_prob": avg_prob,
        "cat_counts": cat_counts,
        "trend_df": trend_df,
        "geo_df": geo_df,
        "mode_df": mode_df,
        "sample_orders": sample_orders,
        "top_actions": top_actions,
        "top_reg": top_reg,
    }


def render_overview(
    filtered: pd.DataFrame,
    model: Any,
    preprocessor: Any,
    metadata: Dict[str, Any],
    feat_imp_df: pd.DataFrame,
    high_threshold: float,
    medium_threshold: float,
    cache_key: str = "default",
) -> None:
    agg = compute_overview_aggregates(cache_key, filtered, high_threshold, medium_threshold)
    total_orders = agg["total_orders"]
    late_count = agg["late_count"]
    late_rate = agg["late_rate"]
    high_count = agg["high_count"]
    high_pct = agg["high_pct"]
    avg_prob = agg["avg_prob"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card kpi-blue">
                <div class="kpi-label">📦 Total Orders</div>
                <div class="kpi-value">{total_orders:,}<span class="kpi-delta-pos">▲ Live</span></div>
                <svg viewBox="0 0 200 28" style="width:100%;height:26px;margin-top:6px;">
                    <path d="M0,22 Q25,18 45,20 T90,14 T135,16 T175,8 L200,10 L200,28 L0,28 Z" fill="rgba(59,130,246,0.22)"/>
                    <path d="M0,22 Q25,18 45,20 T90,14 T135,16 T175,8 L200,10" fill="none" stroke="#3B82F6" stroke-width="2"/>
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card kpi-red">
                <div class="kpi-label">⚠️ Late Deliveries</div>
                <div class="kpi-value">{late_count:,}<span class="kpi-delta-neg">{late_rate:.1f}%</span></div>
                <svg viewBox="0 0 200 28" style="width:100%;height:26px;margin-top:6px;">
                    <path d="M0,20 Q30,24 60,16 T110,18 T155,10 T200,14 L200,28 L0,28 Z" fill="rgba(239,68,68,0.22)"/>
                    <path d="M0,20 Q30,24 60,16 T110,18 T155,10 T200,14" fill="none" stroke="#EF4444" stroke-width="2"/>
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card kpi-green">
                <div class="kpi-label">🛡️ High-Risk Orders</div>
                <div class="kpi-value">{high_count:,}<span class="kpi-delta-warn">{high_pct:.1f}%</span></div>
                <svg viewBox="0 0 200 28" style="width:100%;height:26px;margin-top:6px;">
                    <path d="M0,22 Q35,14 70,19 T130,11 T170,15 T200,9 L200,28 L0,28 Z" fill="rgba(245,158,11,0.20)"/>
                    <path d="M0,22 Q35,14 70,19 T130,11 T170,15 T200,9" fill="none" stroke="#F59E0B" stroke-width="2"/>
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card kpi-purple">
                <div class="kpi-label">🧭 Avg. Risk Probability</div>
                <div class="kpi-value">{avg_prob:.2f}<span class="kpi-delta-pos">{avg_prob:.0%}</span></div>
                <svg viewBox="0 0 200 28" style="width:100%;height:26px;margin-top:6px;">
                    <path d="M0,21 Q30,17 65,20 T120,13 T165,15 T200,8 L200,28 L0,28 Z" fill="rgba(139,92,246,0.22)"/>
                    <path d="M0,21 Q30,17 65,20 T120,13 T165,15 T200,8" fill="none" stroke="#8B5CF6" stroke-width="2"/>
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    r2_1, r2_2, r2_3 = st.columns([1.0, 1.35, 1.25])
    with r2_1:
        st.markdown('<div class="panel-card"><div class="panel-title">🥧 Risk Distribution</div>', unsafe_allow_html=True)
        cat_counts = agg["cat_counts"]
        fig_donut = px.pie(
            cat_counts, names="Risk", values="Count", hole=0.62, color="Risk",
            color_discrete_map={"Low Risk": "#10B981", "Medium Risk": "#F59E0B", "High Risk": "#EF4444"},
        )
        fig_donut.update_traces(textinfo="none")
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#DCE8FA"),
            height=240, margin=dict(t=5, b=5, l=5, r=5),
            legend=dict(orientation="v", y=0.5, x=0.98, font=dict(size=11)),
            annotations=[dict(text=f"<b>{late_rate:.1f}%</b><br><span style='font-size:10px'>Late Rate</span>", x=0.38 if len(cat_counts) else 0.5, y=0.5, font=dict(size=17, color="#FFFFFF"), showarrow=False)],
        )
        st.plotly_chart(fig_donut, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r2_2:
        st.markdown('<div class="panel-card"><div class="panel-title">📈 Delivery Risk Trend</div>', unsafe_allow_html=True)
        trend_df = agg["trend_df"]
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["Period"], y=trend_df["Late Rate"] * 100.0, mode="lines+markers+text",
                text=[f"{v*100:.1f}%" for v in trend_df["Late Rate"]], textposition="top center",
                textfont=dict(color="#E8EFFA", size=10), line=dict(color="#38BDF8", width=3),
                fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.16)", name="Late Delivery Rate",
            )
        )
        fig_trend.add_hline(y=15.0, line_dash="dash", line_color="#94A3B8", annotation_text="Target (<15%)", annotation_font_color="#CBD5E1")
        fig_trend.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1"),
            height=240, margin=dict(t=15, b=10, l=10, r=10),
            yaxis=dict(title="", ticksuffix="%", gridcolor="rgba(255,255,255,0.08)"),
            xaxis=dict(title="", gridcolor="rgba(255,255,255,0.04)"), showlegend=False,
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r2_3:
        st.markdown('<div class="panel-card"><div class="panel-title">🌍 Regional Risk Heatmap</div>', unsafe_allow_html=True)
        geo_df = agg["geo_df"]
        fig_map = px.choropleth(
            geo_df, locations="Location", locationmode="country names", color="Risk",
            color_continuous_scale=["#2563EB", "#F59E0B", "#EF4444"], range_color=[0.2, 0.85],
        )
        fig_map.update_geos(bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)", landcolor="#1E3A6D", subunitcolor="#2C4E8A", showframe=False, showcoastlines=False)
        fig_map.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1"), height=240, margin=dict(t=5, b=5, l=0, r=0), coloraxis_colorbar=dict(title="", tickformat=".0%", len=0.75))
        st.plotly_chart(fig_map, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    r3_1, r3_2, r3_3 = st.columns([1.0, 1.25, 1.25])
    with r3_1:
        st.markdown('<div class="panel-card"><div class="panel-title">🚚 Shipping Mode Analysis</div>', unsafe_allow_html=True)
        mode_df = agg["mode_df"]
        fig_mode = px.bar(mode_df, x="Shipping Mode", y="pct", text=mode_df["pct"].map(lambda v: f"{v:.1f}%"), color="Shipping Mode", color_discrete_sequence=["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6"])
        fig_mode.update_traces(textposition="outside", textfont=dict(color="#FFFFFF"))
        fig_mode.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1"), height=230, showlegend=False, margin=dict(t=20, b=10, l=5, r=5), yaxis=dict(visible=False, range=[0, max(mode_df["pct"].max() * 1.25, 30)]), xaxis=dict(title=""))
        st.plotly_chart(fig_mode, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r3_2:
        st.markdown('<div class="panel-card"><div class="panel-title">🔍 Order Risk Prediction</div>', unsafe_allow_html=True)
        sample_orders = agg["sample_orders"]
        order_labels = [
            f"ORD-{int(r['Order Id']) if pd.notna(r.get('Order Id')) else idx + 10000} | {r.get('Shipping Mode', '')} | {r.get('Order Region', '')}"
            for idx, r in sample_orders.iterrows()
        ]
        sel_idx = st.selectbox("Select Order:", range(len(order_labels)), format_func=lambda i: order_labels[i], label_visibility="collapsed")
        sel_row = sample_orders.iloc[[sel_idx]]
        num_cols, cat_cols = get_feature_columns(sel_row)
        feat_cols = num_cols + cat_cols
        prob = float(sel_row["late_delivery_probability"].iloc[0])
        rcat = assign_risk_category(prob, medium_threshold, high_threshold)
        box_cls = "pred-box-high" if rcat == "High Risk" else ("pred-box-med" if rcat == "Medium Risk" else "pred-box-low")
        prob_color = "#F87171" if rcat == "High Risk" else ("#FBBF24" if rcat == "Medium Risk" else "#34D399")
        explanations = explain_single_order(model, preprocessor, sel_row[feat_cols], metadata["reference_means"], top_k=3)
        factors_html = "".join([f"<div style='font-size:0.82rem;color:#DCE8FA;margin:3px 0;'>✓ {e['factor']}</div>" for e in explanations])
        st.markdown(
            f"""
            <div class="{box_cls}" style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
                <div>
                    <div style="font-size:0.82rem;color:#CBD5E1;">Late Delivery Probability</div>
                    <div style="font-size:2.1rem;font-weight:800;color:{prob_color};line-height:1.1;">{prob:.1%}</div>
                    <div style="font-size:0.82rem;font-weight:600;color:{prob_color};margin-top:4px;">▲ {rcat}</div>
                </div>
                <div style="border-left:1px solid rgba(255,255,255,0.15);padding-left:12px;">
                    <div style="font-size:0.82rem;font-weight:600;color:#FFFFFF;margin-bottom:4px;">Key Factors:</div>
                    {factors_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with r3_3:
        st.markdown('<div class="panel-card"><div class="panel-title">📊 Feature Importance</div>', unsafe_allow_html=True)
        top_imp = feat_imp_df.head(5).sort_values("importance_pct", ascending=True)
        fig_imp = px.bar(top_imp, x="importance_pct", y="feature", orientation="h", text=top_imp["importance_pct"].map(lambda v: f"{v:.1f}%"), color="feature", color_discrete_sequence=["#06B6D4", "#8B5CF6", "#F59E0B", "#10B981", "#3B82F6"])
        fig_imp.update_traces(textposition="outside", textfont=dict(color="#E8EFFA"))
        fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1"), height=230, showlegend=False, margin=dict(t=10, b=10, l=10, r=35), xaxis=dict(visible=False, range=[0, max(top_imp["importance_pct"].max() * 1.25, 10)]), yaxis=dict(title=""))
        st.plotly_chart(fig_imp, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    r4_1, r4_2, r4_3 = st.columns([1.15, 1.45, 0.95])
    with r4_1:
        best_m = metadata["metrics"][metadata["best_model"]]
        gauges_html = (
            render_gauge_svg("ROC-AUC", best_m["roc_auc"], "#3B82F6")
            + render_gauge_svg("Precision", best_m["precision"], "#10B981")
            + render_gauge_svg("Recall", best_m["recall"], "#F59E0B")
            + render_gauge_svg("F1 Score", best_m["f1_score"], "#8B5CF6")
        )
        st.markdown(
            f'<div class="panel-card"><div class="panel-title">🏆 Model Performance</div>'
            f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:4px;align-items:center;">{gauges_html}</div></div>',
            unsafe_allow_html=True,
        )

    with r4_2:
        st.markdown('<div class="panel-card"><div class="panel-title">🚨 High-Risk Orders (Action Required)</div>', unsafe_allow_html=True)
        top_actions = agg["top_actions"]
        rows_html = ""
        for idx, row in top_actions.iterrows():
            oid = f"ORD-{int(row['Order Id']) if pd.notna(row.get('Order Id')) else idx + 10000}"
            cust = f"{str(row.get('Customer Fname', 'Customer'))} {str(row.get('Customer Lname', ''))}".strip()
            reg = str(row.get("Order Region", "Global"))
            prob_v = float(row["late_delivery_probability"])
            lvl = assign_risk_category(prob_v, medium_threshold, high_threshold)
            badge = "badge-high" if lvl == "High Risk" else ("badge-medium" if lvl == "Medium Risk" else "badge-low")
            act = recommend_action(row)
            rows_html += (
                f"<tr style='border-bottom:1px solid rgba(255,255,255,0.07);'>"
                f"<td style='padding:6px 4px;'>{oid}</td><td style='padding:6px 4px;'>{cust[:18]}</td>"
                f"<td style='padding:6px 4px;'>{reg[:16]}</td><td style='padding:6px 4px;font-weight:600;'>{prob_v:.2f}</td>"
                f"<td style='padding:6px 4px;'><span class='{badge}'>{lvl.replace(' Risk','')}</span></td>"
                f"<td style='padding:6px 4px;color:#CBD5E1;'>{act}</td></tr>"
            )
        st.markdown(
            f"""
            <table style="width:100%;border-collapse:collapse;font-size:0.80rem;color:#E8EFFA;">
                <thead><tr style="color:#8CA6D0;border-bottom:1px solid rgba(255,255,255,0.15);text-align:left;">
                    <th style="padding:5px 4px;">Order ID</th><th style="padding:5px 4px;">Customer</th>
                    <th style="padding:5px 4px;">Region</th><th style="padding:5px 4px;">Prob</th>
                    <th style="padding:5px 4px;">Risk</th><th style="padding:5px 4px;">Recommended Action</th>
                </tr></thead><tbody>{rows_html}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with r4_3:
        st.markdown('<div class="panel-card"><div class="panel-title">💡 Key Insights</div>', unsafe_allow_html=True)
        top_reg = agg["top_reg"]
        top_feat = feat_imp_df.iloc[0]["feature"] if not feat_imp_df.empty else "Shipping Pressure"
        top_feat_pct = float(feat_imp_df.iloc[0]["importance_pct"]) if not feat_imp_df.empty else 0.0
        st.markdown(
            f"""
            <div style="font-size:0.82rem;color:#DCE8FA;line-height:1.55;">
                <div>✅ Late delivery rate is <b>{late_rate:.1f}%</b> ({'above' if late_rate > 15 else 'within'} 15% target).</div>
                <div>✅ <b>{top_reg}</b> shows the highest regional delay risk.</div>
                <div>✅ <b>{top_feat}</b> is the top risk driver ({top_feat_pct:.1f}%).</div>
                <div>✅ Prioritize <b>{high_count:,}</b> high-risk orders to protect SLAs.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    artifacts = load_artifacts()
    model = artifacts["model"]
    preprocessor = artifacts["preprocessor"]
    metadata = artifacts["metadata"]
    df = artifacts["scored_df"]
    feat_imp_df = artifacts["feat_imp_df"]

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"
    if "live_stream_orders" not in st.session_state:
        st.session_state["live_stream_orders"] = []
    if "view_mode" not in st.session_state:
        st.session_state["view_mode"] = "Desktop"

    # Fast vectorized risk assignment (100x faster than Python loop on 180k+ rows)
    probs_arr = df["late_delivery_probability"].to_numpy()
    pre_high_t = st.session_state.get("high_threshold", 0.65)
    pre_med_t = st.session_state.get("medium_threshold", 0.35)
    df["dynamic_risk_category"] = np.where(
        probs_arr >= pre_high_t,
        "High Risk",
        np.where(probs_arr >= pre_med_t, "Medium Risk", "Low Risk"),
    )

    with st.sidebar:
        # Top-Left Device View Switcher (Laptop / Mobile)
        vm1, vm2 = st.columns(2)
        with vm1:
            st.button(
                "💻 Laptop",
                key="vm_desktop",
                use_container_width=True,
                type="primary" if st.session_state["view_mode"] == "Desktop" else "secondary",
                on_click=_set_view_mode,
                args=("Desktop",),
            )
        with vm2:
            st.button(
                "📱 Mobile",
                key="vm_mobile",
                use_container_width=True,
                type="primary" if st.session_state["view_mode"] == "Mobile" else "secondary",
                on_click=_set_view_mode,
                args=("Mobile",),
            )

        # Top APL Logistics Brand + Red Swoosh + Live Analytics Pill
        st.markdown(
            """
            <div style="padding:4px 2px 10px 2px;">
                <svg viewBox="0 0 180 22" style="width:130px;height:16px;margin-bottom:-4px;">
                    <path d="M18,18 Q75,2 142,15" fill="none" stroke="#EF4444" stroke-width="3.2" stroke-linecap="round"/>
                </svg>
                <div style="font-size:1.45rem;font-weight:800;color:#FFFFFF;line-height:1.1;">
                    APL <span style="font-weight:500;">Logistics</span>
                </div>
                <div style="font-size:0.80rem;color:#CBD5E1;margin-top:2px;">
                    A <span style="color:#38BDF8;font-style:italic;font-weight:700;">KWE</span> Group Company
                </div>
                <div style="margin-top:10px;display:inline-flex;align-items:center;gap:7px;padding:4px 12px;border-radius:999px;background:rgba(10,25,58,0.85);border:1px solid rgba(56,189,248,0.35);font-size:0.78rem;color:#E2ECFF;">
                    <span style="width:8px;height:8px;border-radius:50%;background:#10B981;display:inline-block;box-shadow:0 0 8px #10B981;"></span>
                    <span>Live Analytics</span>
                    <span style="color:#10B981;font-weight:700;">〰</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Compute quick sidebar highlights before rendering nav badge
        pre_high_count = int((df["late_delivery_probability"] >= st.session_state.get("high_threshold", 0.65)).sum())
        avg_sched_days = float(df["Days for shipment (scheduled)"].mean()) if "Days for shipment (scheduled)" in df.columns else 3.8

        nav_items = [
            ("Dashboard", "🏠  Dashboard"),
            ("Delay Risk Prediction", "📈  Delay Risk Prediction"),
            ("Region Analysis", "📍  Region Analysis"),
            ("Shipping Analysis", "🚢  Shipping Analysis"),
            ("High-Risk Orders", f"⚠️  High-Risk Orders  ({pre_high_count:,})"),
            ("Model Insights", "🧠  Model Insights"),
            ("Reports & Export", "📄  Reports & Export"),
        ]
        for key, label in nav_items:
            btn_type = "primary" if st.session_state["active_page"] == key else "secondary"
            st.button(
                label,
                key=f"nav_{key}",
                use_container_width=True,
                type=btn_type,
                on_click=_set_active_page,
                args=(key,),
            )

        page = st.session_state["active_page"]

        # Compact Upload & Live Stream Controls (all in one app)
        with st.expander("📤 Upload CSV & Live Orders", expanded=True):
            auto_1s_stream = st.toggle(
                "🔴 1-Second Live Stream",
                value=st.session_state.get("auto_1s_stream", False),
                key="auto_1s_stream",
                help="ON: streams & updates all Dashboard charts every 1 second. OFF: shows full CSV dataset.",
            )
            live_only_mode = auto_1s_stream
            sc1, sc2 = st.columns(2)
            with sc1:
                if st.button("⚡ Push Live Order", use_container_width=True, key="btn_push"):
                    new_order = _simulate_live_order(
                        model,
                        preprocessor,
                        metadata,
                        st.session_state.get("high_threshold", 0.65),
                        st.session_state.get("medium_threshold", 0.35),
                    )
                    st.session_state["live_stream_orders"].insert(0, new_order)
                    st.session_state["live_stream_orders"] = st.session_state["live_stream_orders"][:200]
            with sc2:
                if st.button("🗑️ Clear Live", use_container_width=True, key="btn_clear"):
                    st.session_state["live_stream_orders"] = []

            uploaded_file = st.file_uploader("Upload Supply Chain CSV", type=["csv"], key="csv_uploader")

        active_dataset_name = Path(metadata["data_source"]).name
        live_metrics_override = None

        if st.session_state.get("csv_uploader") is not None:
            uploaded_file = st.session_state["csv_uploader"]
            raw_bytes = uploaded_file.getvalue()
            upload_sig = f"{uploaded_file.name}_{len(raw_bytes)}"
            if st.session_state.get("last_upload_sig") != upload_sig:
                st.session_state["last_upload_sig"] = upload_sig
                for k in ("applied_modes", "applied_markets", "applied_segments"):
                    st.session_state.pop(k, None)

                try:
                    up_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8", low_memory=False)
                except UnicodeDecodeError:
                    up_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1", low_memory=False)

                up_clean = clean_raw_dataframe(up_df)
                up_feat = engineer_features(
                    up_clean,
                    region_congestion_map=metadata["region_congestion_map"],
                    global_delay_mean=metadata["global_delay_mean"],
                )
                for col in metadata["numeric_features"]:
                    if col not in up_feat.columns:
                        up_feat[col] = metadata["reference_means"].get(col, 0.0)
                for col in metadata["categorical_features"]:
                    if col not in up_feat.columns:
                        up_feat[col] = "Unknown"

                feat_cols = metadata["numeric_features"] + metadata["categorical_features"]
                up_probs = model.predict_proba(preprocessor.transform(up_feat[feat_cols]))[:, 1]
                up_feat["late_delivery_probability"] = np.round(up_probs, 4)
                up_feat["risk_category"] = np.where(
                    up_probs >= 0.65, "High Risk", np.where(up_probs >= 0.35, "Medium Risk", "Low Risk")
                )

                cached_metrics = None
                if "Late_delivery_risk" in up_feat.columns and up_feat["Late_delivery_risk"].nunique() > 1:
                    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
                    y_true = up_feat["Late_delivery_risk"].astype(int).to_numpy()
                    y_pred = (up_probs >= 0.5).astype(int)
                    cached_metrics = {
                        "roc_auc": round(float(roc_auc_score(y_true, up_probs)), 4),
                        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                    }
                st.session_state["uploaded_scored_df"] = up_feat
                st.session_state["uploaded_metrics"] = cached_metrics

                # Compute dynamic feature importance for the uploaded dataset
                num_imp_rows = []
                target_series = up_feat["Late_delivery_risk"] if "Late_delivery_risk" in up_feat.columns else up_feat["late_delivery_probability"]
                for ncol in metadata["numeric_features"]:
                    if ncol in up_feat.columns and up_feat[ncol].std() > 0:
                        corr = abs(float(up_feat[ncol].corr(target_series)))
                        if not np.isnan(corr):
                            num_imp_rows.append({"feature": ncol, "importance": corr})
                if num_imp_rows:
                    up_imp_df = pd.DataFrame(num_imp_rows).sort_values("importance", ascending=False).reset_index(drop=True)
                    tot_imp = up_imp_df["importance"].sum()
                    up_imp_df["importance_pct"] = (up_imp_df["importance"] / tot_imp) * 100.0 if tot_imp > 0 else 0.0
                    st.session_state["uploaded_feat_imp"] = up_imp_df

            df = st.session_state["uploaded_scored_df"]
            live_metrics_override = st.session_state.get("uploaded_metrics")
            if "uploaded_feat_imp" in st.session_state:
                feat_imp_df = st.session_state["uploaded_feat_imp"]
            active_dataset_name = uploaded_file.name

        dropdowns = get_dropdown_options(f"{active_dataset_name}_{len(df)}", df)
        all_modes = dropdowns["Shipping Mode"]
        all_markets = dropdowns["Market"]
        all_segments = dropdowns["Customer Segment"]

        with st.expander("🎛️ Filters & Thresholds", expanded=False):
            with st.form("filters_form"):
                sel_modes_in = st.multiselect(
                    "Shipping Mode",
                    all_modes,
                    default=st.session_state.get("applied_modes", all_modes),
                )
                sel_markets_in = st.multiselect(
                    "Market",
                    all_markets,
                    default=st.session_state.get("applied_markets", all_markets),
                )
                sel_segments_in = st.multiselect(
                    "Customer Segment",
                    all_segments,
                    default=st.session_state.get("applied_segments", all_segments),
                )
                hi_in = st.slider(
                    "High-Risk Threshold",
                    0.45,
                    0.90,
                    float(st.session_state.get("high_threshold", 0.65)),
                    0.05,
                )
                med_in = st.slider(
                    "Medium-Risk Threshold",
                    0.15,
                    float(round(hi_in - 0.05, 2)),
                    min(float(st.session_state.get("medium_threshold", 0.35)), float(round(hi_in - 0.05, 2))),
                    0.05,
                )
                if st.form_submit_button("✅ Apply Filters", use_container_width=True):
                    st.session_state["applied_modes"] = sel_modes_in
                    st.session_state["applied_markets"] = sel_markets_in
                    st.session_state["applied_segments"] = sel_segments_in
                    st.session_state["high_threshold"] = hi_in
                    st.session_state["medium_threshold"] = med_in

            selected_modes = st.session_state.get("applied_modes", all_modes)
            selected_markets = st.session_state.get("applied_markets", all_markets)
            selected_segments = st.session_state.get("applied_segments", all_segments)
            high_threshold = float(st.session_state.get("high_threshold", 0.65))
            medium_threshold = float(st.session_state.get("medium_threshold", 0.35))

            if st.button("🔄 Retrain Models", use_container_width=True, key="btn_retrain"):
                with st.spinner("Retraining models on dataset..."):
                    run_training_pipeline(PROJECT_ROOT)
                    st.cache_resource.clear()
                st.rerun()

        # Update sidebar highlights from active dataset (after CSV upload check)
        active_high_count = int((df["late_delivery_probability"] >= st.session_state.get("high_threshold", 0.65)).sum())
        active_avg_days = float(df["Days for shipment (scheduled)"].mean()) if "Days for shipment (scheduled)" in df.columns else 3.8

        # Key Highlights Card (matches reference sidebar)
        st.markdown(
            f"""
            <div style="margin-top:8px;padding:12px 10px;border-radius:12px;background:rgba(12,26,58,0.85);border:1px solid rgba(56,189,248,0.28);">
                <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.86rem;font-weight:600;color:#FFFFFF;margin-bottom:8px;">
                    <span>✨ Key Highlights</span>
                    <span style="color:#60A5FA;">📶</span>
                </div>
                <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px;text-align:center;">
                    <div style="border-right:1px solid rgba(255,255,255,0.10);padding-right:4px;">
                        <div style="font-size:0.95rem;">📦</div>
                        <div style="font-size:0.92rem;font-weight:700;color:#60A5FA;">{len(df):,}</div>
                        <div style="font-size:0.65rem;color:#9FB5D9;">Total Orders</div>
                    </div>
                    <div style="border-right:1px solid rgba(255,255,255,0.10);padding-right:4px;">
                        <div style="font-size:0.95rem;">⚠️</div>
                        <div style="font-size:0.92rem;font-weight:700;color:#F87171;">{active_high_count:,}</div>
                        <div style="font-size:0.65rem;color:#9FB5D9;">High Risk Orders</div>
                    </div>
                    <div>
                        <div style="font-size:0.95rem;">🕒</div>
                        <div style="font-size:0.92rem;font-weight:700;color:#34D399;">{active_avg_days:.1f} Days</div>
                        <div style="font-size:0.65rem;color:#9FB5D9;">Avg Delivery</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Ship Banner + Footer (matches reference sidebar)
        st.markdown(
            """
            <div style="margin-top:10px;padding:10px 12px;border-radius:12px;background:linear-gradient(135deg,rgba(15,35,78,0.9),rgba(8,18,42,0.95));border:1px solid rgba(56,189,248,0.25);display:flex;align-items:center;justify-content:space-between;gap:8px;">
                <div style="line-height:1.25;">
                    <div style="font-size:0.80rem;color:#FFFFFF;font-weight:600;">Smarter Logistics.</div>
                    <div style="font-size:0.78rem;color:#38BDF8;font-weight:600;">A Stronger Tomorrow.</div>
                </div>
                <svg viewBox="0 0 110 46" style="width:92px;height:40px;flex-shrink:0;">
                    <rect x="18" y="14" width="14" height="9" rx="1" fill="#EF4444"/>
                    <rect x="34" y="14" width="14" height="9" rx="1" fill="#F59E0B"/>
                    <rect x="50" y="14" width="14" height="9" rx="1" fill="#3B82F6"/>
                    <rect x="26" y="4" width="14" height="9" rx="1" fill="#38BDF8"/>
                    <rect x="42" y="4" width="14" height="9" rx="1" fill="#10B981"/>
                    <rect x="68" y="6" width="11" height="17" rx="1.5" fill="#E2E8F0"/>
                    <polygon points="8,25 98,25 88,36 16,36" fill="#1E3A8A" stroke="#60A5FA" stroke-width="1"/>
                    <path d="M2,40 Q28,36 55,40 T106,40" fill="none" stroke="#38BDF8" stroke-width="1.5" opacity="0.8"/>
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.get("view_mode") == "Mobile":
        st.markdown(
            """
            <style>
            .main .block-container {
                max-width: 430px !important;
                margin: 12px auto !important;
                padding: 16px 14px !important;
                border: 2px solid rgba(56, 189, 248, 0.45);
                border-radius: 28px;
                background: #070F22;
                box-shadow: 0 12px 40px rgba(0, 0, 0, 0.65);
            }
            .apl-header { flex-direction: column; align-items: flex-start; gap: 8px; padding: 12px; }
            .apl-title { font-size: 1.15rem; }
            .apl-footer { flex-direction: column; gap: 4px; }
            div[data-testid="stHorizontalBlock"] { flex-direction: column !important; }
            div[data-testid="column"] { width: 100% !important; flex: 1 1 100% !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="apl-header">
            <div>
                <div class="apl-title">Machine Learning–Based Late Delivery <span>Risk Prediction</span></div>
                <div class="apl-subtitle">in Global Supply Chain Operations &nbsp;|&nbsp; 📊 Predict • Prioritize • Optimize</div>
            </div>
            <div>
                <span class="apl-badge">🎓 Final Year Project - M.Sc. (Data Science)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Vectorized dynamic risk category assignment
    p_vals = df["late_delivery_probability"].to_numpy()
    df["dynamic_risk_category"] = np.where(
        p_vals >= high_threshold,
        "High Risk",
        np.where(p_vals >= medium_threshold, "Medium Risk", "Low Risk"),
    )
    if (
        len(selected_modes) == len(all_modes)
        and len(selected_markets) == len(all_markets)
        and len(selected_segments) == len(all_segments)
    ):
        filtered = df
    else:
        filtered = df[df["Shipping Mode"].isin(selected_modes) & df["Market"].isin(selected_markets) & df["Customer Segment"].isin(selected_segments)]

    if filtered.empty:
        st.warning("No orders match the current sidebar filters.")
        return

    def _render_live_dashboard_block() -> None:
        nonlocal df, filtered, active_dataset_name, feat_imp_df, metadata
        if auto_1s_stream:
            new_order = _simulate_live_order(
                model,
                preprocessor,
                metadata,
                high_threshold,
                medium_threshold,
            )
            st.session_state["live_stream_orders"].insert(0, new_order)
            st.session_state["live_stream_orders"] = st.session_state["live_stream_orders"][:100]

        stream_sig = "none"
        live_orders_list = st.session_state.get("live_stream_orders", [])
        cur_df = df
        cur_filtered = filtered
        cur_feat_imp = feat_imp_df
        cur_meta = metadata
        cur_name = active_dataset_name

        if live_orders_list:
            latest = live_orders_list[0]
            stream_sig = f"{len(live_orders_list)}_{latest['order_id']}"
            live_rows_df = pd.DataFrame(live_orders_list)
            for col in cur_df.columns:
                if col not in live_rows_df.columns:
                    live_rows_df[col] = np.nan

            if live_only_mode:
                cur_df = live_rows_df[cur_df.columns].copy()
                cur_name = f"Live Stream ({len(cur_df)} orders)"
                cur_feat_imp, cur_meta = _compute_dynamic_imp_and_metrics(cur_df, cur_meta, cur_feat_imp)
            else:
                cur_df = pd.concat([live_rows_df[cur_df.columns], cur_df], ignore_index=True)

            p_live = cur_df["late_delivery_probability"].to_numpy()
            cur_df["dynamic_risk_category"] = np.where(
                p_live >= high_threshold,
                "High Risk",
                np.where(p_live >= medium_threshold, "Medium Risk", "Low Risk"),
            )
            if live_only_mode:
                cur_filtered = cur_df
            elif (
                len(selected_modes) == len(all_modes)
                and len(selected_markets) == len(all_markets)
                and len(selected_segments) == len(all_segments)
            ):
                cur_filtered = cur_df
            else:
                cur_filtered = cur_df[cur_df["Shipping Mode"].isin(selected_modes) & cur_df["Market"].isin(selected_markets) & cur_df["Customer Segment"].isin(selected_segments)]

            l_prob = float(latest["late_delivery_probability"])
            l_cat = latest["risk_category"]
            l_badge = "badge-high" if l_cat == "High Risk" else ("badge-medium" if l_cat == "Medium Risk" else "badge-low")
            high_live_cnt = sum(1 for x in live_orders_list if x["risk_category"] == "High Risk")
            avg_live_prob = float(np.mean([x["late_delivery_probability"] for x in live_orders_list]))
            st.markdown(
                f"""
                <div class="panel-card" style="border-left:4px solid #38BDF8;margin-bottom:14px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
                        <div>
                            <span style="color:#38BDF8;font-weight:700;">⚡ LIVE STREAM ({'1s AUTO' if auto_1s_stream else 'MANUAL'})</span>
                            &nbsp;|&nbsp; Orders: <b>{len(live_orders_list)}</b>
                            &nbsp;|&nbsp; High Risk: <b style="color:#F87171;">{high_live_cnt}</b>
                            &nbsp;|&nbsp; Live Avg Prob: <b>{avg_live_prob:.1%}</b>
                        </div>
                        <div>
                            Latest: <b>{latest['order_id']}</b> ({latest['timestamp']}) • {latest['Shipping Mode']} • {latest['Order Country']}
                            • <b>{l_prob:.1%}</b> <span class="{l_badge}">{l_cat}</span> → <i>{latest['recommended_action']}</i>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if live_metrics_override is not None and not (live_orders_list and live_only_mode):
            cur_meta = {**cur_meta, "metrics": {**cur_meta["metrics"], cur_meta["best_model"]: live_metrics_override}}

        overview_key = f"{cur_name}_{stream_sig}_{len(cur_filtered)}_{high_threshold}_{medium_threshold}"
        render_overview(cur_filtered, model, preprocessor, cur_meta, cur_feat_imp, high_threshold, medium_threshold, cache_key=overview_key)

    live_orders_list = st.session_state.get("live_stream_orders", [])

    if page == "Dashboard":
        frag_decorator = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
        if auto_1s_stream and frag_decorator is not None:
            @frag_decorator(run_every=1)
            def _live_tick() -> None:
                _render_live_dashboard_block()
            _live_tick()
        else:
            _render_live_dashboard_block()
            if auto_1s_stream:
                time.sleep(1)
                st.rerun()
    elif page == "Delay Risk Prediction":
        st.subheader("🎯 Real-Time Pre-Shipment Order Risk Prediction")
        with st.form("realtime_pred_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                in_mode = st.selectbox("Shipping Mode", all_modes)
                in_sched = st.number_input("Scheduled Shipping Days", 0, 14, 2)
                in_market = st.selectbox("Market", all_markets)
                in_region = st.selectbox("Order Region", dropdowns["Order Region"])
            with c2:
                in_seg = st.selectbox("Customer Segment", all_segments)
                in_status = st.selectbox("Order Status", dropdowns["Order Status"])
                in_pay = st.selectbox("Payment Type", dropdowns["Type"])
                in_dept = st.selectbox("Department Name", dropdowns["Department Name"])
            with c3:
                in_cat = st.selectbox("Category Name", dropdowns["Category Name"])
                in_qty = st.number_input("Order Item Quantity", 1, 50, 2)
                in_price = st.number_input("Product Price ($)", 5.0, 2000.0, 150.0)
                in_disc = st.slider("Discount Rate", 0.0, 0.50, 0.10, 0.05)
            submit = st.form_submit_button("⚡ Predict Late Delivery Risk", use_container_width=True)
        if submit:
            sales_v = in_price * in_qty
            disc_v = sales_v * in_disc
            tot_v = sales_v - disc_v
            prof_v = tot_v * 0.15
            single_raw = pd.DataFrame([{
                "Type": in_pay, "Days for shipment (scheduled)": in_sched, "Benefit per order": prof_v,
                "Sales per customer": tot_v * 2.0, "Category Name": in_cat, "Customer Segment": in_seg,
                "Department Name": in_dept, "Latitude": metadata["reference_means"].get("Latitude", 20.0),
                "Longitude": metadata["reference_means"].get("Longitude", 0.0), "Market": in_market,
                "Order Item Discount": disc_v, "Order Item Discount Rate": in_disc,
                "Order Item Product Price": in_price, "Order Item Profit Ratio": 0.15,
                "Order Item Quantity": in_qty, "Sales": sales_v, "Order Item Total": tot_v,
                "Order Profit Per Order": prof_v, "Order Region": in_region, "Order Status": in_status,
                "Product Price": in_price, "Shipping Mode": in_mode,
            }])
            single_feat = engineer_features(single_raw, metadata["region_congestion_map"], metadata["global_delay_mean"])
            for col in metadata["numeric_features"]:
                if col not in single_feat.columns:
                    single_feat[col] = metadata["reference_means"].get(col, 0.0)
            for col in metadata["categorical_features"]:
                if col not in single_feat.columns:
                    single_feat[col] = "Unknown"
            feat_cols = metadata["numeric_features"] + metadata["categorical_features"]

            prob = float(model.predict_proba(preprocessor.transform(single_feat[feat_cols]))[0, 1])
            rcat = assign_risk_category(prob, medium_threshold, high_threshold)
            exps = explain_single_order(model, preprocessor, single_feat[feat_cols], metadata["reference_means"], top_k=5)

            seq = st.session_state.get("live_seq", 20000) + 1
            st.session_state["live_seq"] = seq
            st.session_state["live_stream_orders"].insert(0, {
                "order_id": f"ORD-LIVE-{seq}",
                "Order Id": seq,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "Customer Fname": "Custom",
                "Customer Lname": f"Order {seq}",
                "Shipping Mode": in_mode,
                "Order Region": in_region,
                "Market": in_market,
                "Order Country": "United States",
                "Customer Segment": in_seg,
                "Order Status": in_status,
                "Days for shipment (scheduled)": in_sched,
                "Order Item Quantity": in_qty,
                "Sales": sales_v,
                "late_delivery_probability": round(prob, 4),
                "risk_category": rcat,
                "Late_delivery_risk": int(prob >= high_threshold),
                "shipping_pressure_index": round(float(single_feat["shipping_pressure_index"].iloc[0]), 4),
                "regional_congestion_index": round(float(single_feat["regional_congestion_index"].iloc[0]), 4),
                "recommended_action": recommend_action(single_feat.iloc[0]),
            })

            r1, r2, r3 = st.columns(3)
            r1.metric("Late Delivery Probability", f"{prob:.1%}")
            r2.metric("Risk Category", rcat)
            r3.metric("Shipping Pressure Index", f"{float(single_feat['shipping_pressure_index'].iloc[0]):.2f}")
            st.dataframe(pd.DataFrame(exps), use_container_width=True, hide_index=True)
    elif page == "Region Analysis":
        st.subheader("🌍 Regional & Market Risk Heatmap")
        pivot = filtered.pivot_table(index="Order Region", columns="Shipping Mode", values="late_delivery_probability", aggfunc="mean").fillna(0.0)
        fig_h = px.imshow(pivot, text_auto=".0%", aspect="auto", color_continuous_scale="RdYlGn_r")
        fig_h.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8EFFA"), height=540)
        st.plotly_chart(fig_h, use_container_width=True)
    elif page == "Shipping Analysis":
        st.subheader("🚚 Shipping Mode & Pressure Analysis")
        mode_stats = filtered.groupby("Shipping Mode", as_index=False).agg(Mean_Probability=("late_delivery_probability", "mean"), High_Risk_Orders=("dynamic_risk_category", lambda s: (s == "High Risk").sum()), Total_Orders=("late_delivery_probability", "count"))
        st.dataframe(mode_stats, use_container_width=True, hide_index=True)
        fig_box = px.box(filtered.sample(min(len(filtered), 5000), random_state=42), x="Shipping Mode", y="late_delivery_probability", color="Shipping Mode")
        fig_box.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8EFFA"))
        st.plotly_chart(fig_box, use_container_width=True)
    elif page == "High-Risk Orders":
        st.subheader("🚨 High-Risk Orders Action Queue")
        hr = filtered[filtered["dynamic_risk_category"] == "High Risk"].sort_values(["late_delivery_probability", "Sales"], ascending=[False, False]).copy()
        hr["Recommended Action"] = hr.apply(recommend_action, axis=1)
        cols = [c for c in ["Order Customer Id", "Customer Fname", "Market", "Order Region", "Shipping Mode", "Order Item Quantity", "Sales", "late_delivery_probability", "Recommended Action"] if c in hr.columns]
        st.dataframe(hr[cols].head(300), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Export High-Risk Queue (CSV)", hr[cols].to_csv(index=False).encode("utf-8"), "high_risk_orders.csv", "text/csv")
    elif page == "Model Insights":
        st.subheader("📊 Model Benchmark & Global Feature Importance")
        rows = [{"Model": k, **v} for k, v in metadata["metrics"].items()]
        st.dataframe(pd.DataFrame(rows).drop(columns=["confusion_matrix"], errors="ignore"), use_container_width=True, hide_index=True)
        fig_fi = px.bar(feat_imp_df.head(15).sort_values("importance_pct"), x="importance_pct", y="feature", orientation="h")
        fig_fi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8EFFA"), height=500)
        st.plotly_chart(fig_fi, use_container_width=True)
    elif page == "Reports & Export":
        st.subheader("📄 Reports & Export")
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("⬇️ Download Full Scored Dataset (CSV)", filtered.to_csv(index=False).encode("utf-8"), "scored_supply_chain.csv", "text/csv", use_container_width=True)
        with c2:
            hr_exp = filtered[filtered["dynamic_risk_category"] == "High Risk"]
            st.download_button("⬇️ Download High-Risk Orders (CSV)", hr_exp.to_csv(index=False).encode("utf-8"), "high_risk_orders.csv", "text/csv", use_container_width=True)

    st.markdown(
        f"""
        <div class="apl-footer">
            <div>🕒 Last Updated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}</div>
            <div>🗄️ Dataset: {active_dataset_name} &nbsp;|&nbsp; Model: {metadata['best_model']}</div>
            <div>📈 From Reactive to Predictive – Building a Smarter Supply Chain</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
