.PHONY: setup data features train evaluate api app docker test

setup:
	pip install -r requirements.txt

demo:
	python scripts/generate_demo_data.py
	python src/features/build_features.py

data:
	python src/data/ucdp_ingestor.py
	python src/data/worldbank_ingestor.py
	python src/data/gdelt_ingestor.py

features:
	python src/features/build_features.py

train:
	python src/models/train_risk_model.py

evaluate:
	python src/evaluation/evaluate.py
	python src/models/explain.py
	python scripts/generate_predictions.py

api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

app:
	streamlit run app/Home.py

test:
	pytest tests/

docker:
	docker-compose build
	docker-compose up
