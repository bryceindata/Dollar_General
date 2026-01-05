# Dollar General — Marketing ROI + Personalization Decision Science (Executive-Ready)

**Narrative:** *Translate marketing chaos into decision clarity.*  
This repo demonstrates an end-to-end **Decision Science & Analytics** workflow aligned to **Enterprise Marketing + Personalization**:
- **Which campaigns drive incremental sales (ROI)?**
- **Which customer segments respond to which offers?**
- **How do we automate KPI reporting that leaders trust?**

---

## Executive Summary (What this delivers)
1. **Executive KPI Dashboard (Streamlit)**: campaign ROI, incrementality proxy, segment response, category performance.
2. **PySpark ETL + Feature Store**: scalable pipeline to transform event-level marketing data into model-ready features.
3. **ML Modeling**:
   - Response/propensity model (LightGBM/XGBoost when available; sklearn fallback)
   - Uplift-style lift scoring (two-model approach)
   - Feature importance + cross-validation
4. **Incrementality Simulation (Practical)**: lightweight methodology to estimate incremental lift using matched holdout and difference-in-differences style metrics.
5. **Power BI Exec Screens**: screenshot-ready mock dashboard exports (drop into PowerPoint).

**Dummy data** included for top DG-style profitable categories:
- Snacks & Candy
- Beverages
- Tobacco / Nicotine Alternatives
- Household Essentials

---

## Quickstart
### 1) Create env + install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

(Optional) Install boosted-tree libs:
```bash
pip install -r requirements-ml.txt
```

### 2) Generate dummy data
```bash
python scripts/generate_dummy_data.py
```

### 3) Run PySpark ETL + features
```bash
python scripts/spark_etl_features.py
```

### 4) Train models
```bash
python scripts/train_models.py
```

### 5) Launch Streamlit dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## Repository Structure
- `data/`  
  - `raw/` generated raw tables (customers, transactions, campaigns, impressions, offers)
  - `processed/` ETL outputs (Spark)
  - `features/` model-ready features
- `scripts/` data gen, ETL, modeling
- `notebooks/` executive + analyst walk-throughs (optional)
- `app/` Streamlit dashboard
- `powerbi/` screenshot exports + mock layout

---

## Architecture (High-Level)
```mermaid
flowchart LR
  A[Raw Tables\n(customers, transactions, impressions, campaigns)] --> B[PySpark ETL\njoin + clean + aggregate]
  B --> C[Feature Store\n(customer x campaign x week)]
  C --> D[ML Training\npropensity + uplift proxy]
  D --> E[Scores + KPIs\nROI, lift, segments]
  E --> F[Streamlit Exec Dashboard]
  E --> G[Power BI Screenshots\n(export-ready)]
```

---

## What an Executive Can Do With This
- **Fund / Cut / Redesign** campaigns based on incremental revenue per $ spend
- **Target** offers to segments most likely to respond (and least likely to waste discounts)
- **Explain** results with transparent feature importance and sanity checks
- **Automate** recurring KPI reporting to reduce “spreadsheet chaos”

---

## Notes
- This repo uses **synthetic** data that mimics retail marketing + basket behavior patterns.
- The incrementality method is intentionally **practical** (good enough for decision support) and clearly documented.

