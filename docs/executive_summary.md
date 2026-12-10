# Executive Summary: Predictive Late Delivery Risk Intelligence

**To:** APL Logistics (KWE Group) Leadership & Government / Trade Stakeholders  
**Subject:** Transforming Supply Chain Operations from Reactive Delay Handling to Proactive Risk Intelligence  

---

## 1. Strategic Challenge

Global supply chains face persistent volatility across maritime, air, and last-mile corridors. When shipments miss their Service Level Agreements (SLAs), organizations incur:
- **Direct financial penalties** and expedited recovery freight costs.
- **Port and customs bottlenecks** that ripple across regional trade networks.
- **Customer attrition** driven by uncommunicated delivery failures.

Historically, analytics teams could only diagnose delays *after* they occurred. Operations teams lacked a pre-shipment early-warning system.

---

## 2. Solution Overview

We have developed a **Machine Learning–Based Late Delivery Risk Prediction System** paired with a **real-time Streamlit Operations Dashboard** (`app.py`):

1. **Pre-Shipment Risk Scoring:** Evaluates every order *before dispatch* using only pre-shipment attributes (shipping mode, scheduled window, regional lane, order complexity, and payment/order status)—eliminating post-shipment data leakage.
2. **Quantitative Risk Tiers:** Assigns each order a **Late Delivery Probability (0–1)** and classifies it into **Low Risk**, **Medium Risk**, or **High Risk** (with dynamically adjustable thresholds).
3. **Explainable AI:** Surfaces the exact factors driving each high-risk flag (e.g., tight 1-day SLA, high regional congestion, or order hold status) to build operator trust and auditability.
4. **Actionable Operations Queue:** Prioritizes high-risk, high-value orders with concrete interventions (carrier upgrade, hub rerouting, hold resolution, or proactive customer notification) and supports one-click CSV export.

---

## 3. Core KPIs Tracked

| KPI | Operational Meaning |
|---|---|
| **Late Delivery Probability** | Calibrated 0–100% likelihood of SLA breach prior to shipment |
| **High-Risk Order Count & %** | Volume of orders requiring immediate operational intervention |
| **Sales Value at High Risk** | Total revenue exposure concentrated in high-risk shipments |
| **Key Risk Drivers** | Top structural & order-level factors (mode, region, pressure index) |

---

## 4. Governance & Public-Sector Relevance

For government trade, customs, and infrastructure stakeholders:
- **Transparency & Auditability:** All predictions exclude personally identifiable customer information (PII) and provide human-readable feature attributions.
- **Corridor Bottleneck Visibility:** Regional & Mode Risk Heatmaps highlight systemic transit bottlenecks across global markets, supporting targeted infrastructure and customs-clearance investments.
- **Resilience:** Shifting from reactive firefighting to predictive triage reduces emergency freight emissions, lowers penalty exposure, and strengthens supply chain reliability.
