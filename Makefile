.PHONY: data verify reproduce test

data:
	python scripts/fetch_data.py
verify:
	python scripts/verify_data.py
	python scripts/validate_forecasts.py
reproduce:
	python scripts/reproduce.py
test:
	python -m pytest -q
