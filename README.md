# APL Logistics — Late Delivery Risk Prediction System

End-to-end Machine Learning & Real-Time Operations Dashboard for predicting late delivery risk **before shipment** in global supply chain operations.

## Project Structure

```text
D:\UN\
├── APL_Logistics.csv              # Supply chain dataset
├── requirements.txt               # Python dependencies
├── run_project.bat                # One-click local launcher
├── app.py                         # Real-time Streamlit Operations Dashboard
├── .streamlit/
│   └── config.toml                # Dark-navy UI theme
├── src/
│   ├── __init__.py
│   ├── data_generator.py          # DataCo-schema fallback generator
│   ├── preprocessing.py           # Data cleaning, leakage prevention & feature engineering
│   ├── explainability.py          # Global importance & per-order risk drivers
│   └── train.py                   # Logistic Regression, Random Forest, XGBoost/GB training
├── models/                        # Generated model & scored order artifacts
└── docs/
    ├── research_paper.md          # Full research paper (EDA, methodology, insights)
    └── executive_summary.md       # Executive summary for leadership & stakeholders
```

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train models & generate artifacts**
   ```bash
   python -m src.train
   ```

3. **Launch the real-time Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```
