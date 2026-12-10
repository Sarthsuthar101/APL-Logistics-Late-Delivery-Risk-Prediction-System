# APL Logistics — Late Delivery Risk Prediction System
#run full project :cd /d D:\UN && python -m streamlit run app.py --server.port 8501
End-to-end Machine Learning & Real-Time Operations Dashboard for predicting late delivery risk **before shipment** in global supply chain operations.

## Project Structure

```
d:\UN\
├── APL_Logistics.csv              # Supply chain dataset
├── requirements.txt               # Python dependencies
├── train_model.py                 # End-to-end training, evaluation & artifact export
├── app.py                         # Real-time Streamlit Operations Dashboard
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Data cleaning, leakage prevention & feature engineering
│   └── modeling.py                # Logistic Regression, Random Forest, XGBoost & explainability
├── artifacts/                     # Generated after running train_model.py
│   ├── best_model.joblib
│   ├── preprocessor.joblib
│   ├── model_metrics.json
│   ├── feature_importance.csv
│   └── scored_orders.parquet
└── docs/
    ├── research_paper.md          # Full research paper (EDA, methodology, insights)
    └── executive_summary.md       # Executive summary for leadership & government stakeholders
```

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train models & generate artifacts**
   ```bash
   python train_model.py
   ```
   This runs preprocessing, feature engineering, trains Logistic Regression (baseline), Random Forest, and XGBoost, evaluates ROC-AUC / Precision / Recall / F1 / Confusion Matrix, selects the best model, and saves artifacts to `artifacts/`.

3. **Launch the real-time Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```
