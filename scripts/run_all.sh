#!/usr/bin/env bash
set -e
python scripts/generate_dummy_data.py
python scripts/spark_etl_features.py
python scripts/train_models.py
python scripts/incrementality_report.py
echo "Now run: streamlit run app/streamlit_app.py"
