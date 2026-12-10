# Machine Learning–Based Late Delivery Risk Prediction in Global Supply Chain Operations

**Prepared for:** APL Logistics (KWE Group) & Unified Mentor  
**Domain:** Global Supply Chain & Predictive Logistics Intelligence  

---

## 1. Abstract & Background

Global logistics networks operate under tight Service Level Agreements (SLAs) across multi-tier international corridors. Late deliveries trigger contractual penalties, expedited freight costs, and customer churn. Traditional supply chain analytics are retrospective—explaining *why* shipments were delayed after the SLA breach has already occurred.

This project introduces a **forward-looking, pre-shipment predictive risk system** that answers:  
> *Which orders are likely to be delayed **before** they are shipped, and why?*

By scoring every incoming order with a calibrated **Late Delivery Probability (0–1)**, assigning an actionable **Risk Category** (`Low Risk`, `Medium Risk`, `High Risk`), and surfacing **per-order explainable risk drivers**, operations teams can intervene proactively via carrier upgrades, hub rerouting, order splitting, or early customer communication.

---

## 2. Dataset & Leakage Prevention

The system is designed around the **DataCo Smart Supply Chain** schema (40+ order, customer, product, financial, and logistics attributes) with target `Late_delivery_risk` (`1 = Late`, `0 = On-Time/Advance`).

### Strict Pre-Shipment Feature Boundary
A critical methodological requirement is preventing **post-shipment data leakage**:
- **Excluded from model features:** `Days for shipping (real)` and `Delivery Status` are only known *after* delivery completes and are therefore strictly excluded from `X`.
- **Excluded PII & Identifiers:** `Customer Fname`, `Customer Lname`, `Customer Street`, `Customer Zipcode`, `Customer Id`, and `Order Customer Id` are excluded to preserve privacy and prevent memorization.

---

## 3. Data Science Methodology

### 3.1 Data Preprocessing (`src/preprocessing.py`)
- **Missing & Inconsistent Values:** Numeric fields are coerced and median-imputed; categorical fields are standardized and mode-imputed.
- **Categorical Encoding:** Low- and medium-cardinality categoricals (`Shipping Mode`, `Market`, `Order Region`, `Order Status`, `Customer Segment`, `Category Name`, `Department Name`, `Type`) are encoded via `OneHotEncoder(handle_unknown="ignore")`.
- **Feature Scaling:** Numerical features are standardized with `StandardScaler` inside a scikit-learn `ColumnTransformer`.
- **Class Imbalance:** Handled via `class_weight="balanced"` for linear/tree baselines and automatic `SMOTE` resampling (via `imbalanced-learn`) when class imbalance exceeds the 35%–65% band.

### 3.2 Domain Feature Engineering
Five operational indicators are engineered prior to model training:
1. **`shipping_pressure_index`** = $\frac{\text{Order Item Quantity}}{\text{Days for shipment (scheduled)} + 0.5}$  
   Captures fulfillment strain when large order quantities face compressed shipping windows.
2. **`mode_risk_flag`**  
   Ordinal SLA tightness indicator (`First Class = 3`, `Second Class = 2`, `Same Day = 1`, `Standard Class = 0`).
3. **`regional_congestion_index`**  
   Smoothed target-encoded delay rate per `Order Region`, computed **strictly on the training split** ($m$-estimate smoothing with $m = 20$) to prevent target leakage into validation/test splits.
4. **`order_complexity_score`**  
   Composite of $\log(1 + \text{Quantity})$, `Order Item Discount Rate`, and $\log(1 + \text{Order Item Total})$.
5. **`discount_impact` & `negative_profit_flag`**  
   Captures promotional volume spikes and margin-constrained orders that may receive lower fulfillment priority.

### 3.3 Model Development & Evaluation (`src/train.py`)
Three model families are trained and benchmarked on a stratified 80/20 split:
- **Baseline:** Logistic Regression (`class_weight="balanced"`) — provides a transparent linear benchmark.
- **Ensemble:** Random Forest Classifier (`n_estimators=200`, `max_depth=12`).
- **Gradient Boosting:** XGBoost Classifier (with automatic fallback to scikit-learn `GradientBoostingClassifier`).

Each model is evaluated on:
- **ROC-AUC:** Overall discrimination quality across all probability thresholds.
- **Precision:** Minimizes false delay alarms to avoid wasted expediting spend.
- **Recall:** Maximizes capture of true late deliveries to protect SLAs.
- **F1 Score & Confusion Matrix:** Error pattern analysis between false positives and false negatives.

Exact benchmark scores for each run are persisted to `models/metadata.json`.

---

## 4. Explainability & Operational Trust (`src/explainability.py`)

Operational adoption requires transparency. The system provides:
- **Global Feature Importance:** Ranks the top structural drivers of delay across the network (saved to `models/feature_importance.csv`).
- **Order-Level Local Explanations:** Uses SHAP (`TreeExplainer` / linear attribution) with a deterministic perturbation fallback to list the top 5 factors driving *that specific order's* risk score and whether each factor increases or reduces delay risk.

---

## 5. Key Insights & Operational Recommendations

1. **Tight SLA Modes Drive Disproportionate Risk:** `First Class` (1-day) and `Second Class` (2-day) shipments frequently exhibit higher delay rates than `Standard Class` (4-day) due to zero buffer for hub handoffs.  
   *Recommendation:* Pre-stage high-velocity SKUs near regional hubs for expedited modes and enforce cut-off times.
2. **Regional Congestion Must Inform Routing:** High-congestion corridors (e.g., emerging markets or cross-border lanes) compound tight shipping windows.  
   *Recommendation:* Dynamically route `High Risk` orders (`prob >= 0.65`) through alternate regional hubs or add proactive buffer communication.
3. **Hold & Pending Payment Orders Cascade into SLA Breaches:** Orders in `ON_HOLD` or `PENDING_PAYMENT` lose critical fulfillment hours before dispatch.  
   *Recommendation:* Trigger automated credit/hold clearance alerts in the Operations Action Panel.
4. **Threshold-Driven Resource Allocation:** Operations teams can tune the Risk Threshold Slider in the Streamlit dashboard to match daily expediting capacity.
