.PHONY: install validate train test api
install:
	python -m pip install -r requirements.txt
	python -m pip install -e .
validate:
	python scripts/validate_data.py --data data/raw/creditcard.csv
train:
	python -m fraud_detection.train --data data/raw/creditcard.csv
test:
	pytest
api:
	uvicorn app.main:app --reload
