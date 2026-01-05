setup:
	pip install -r requirements.txt

data:
	python scripts/generate_dummy_data.py

etl:
	python scripts/spark_etl_features.py

train:
	python scripts/train_models.py

inc:
	python scripts/incrementality_report.py

app:
	streamlit run app/streamlit_app.py

all: data etl train inc
