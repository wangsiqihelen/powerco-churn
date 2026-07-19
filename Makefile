.PHONY: data ablation train evaluate notebooks test lint all clean

data:
	python -m powerco_churn.data

train: data
	python -m powerco_churn.train

ablation:
	python -m powerco_churn.feature_ablation

evaluate:
	python -m powerco_churn.evaluate

notebooks:
	jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/*.ipynb

test:
	pytest

lint:
	ruff check src tests

all: data train evaluate notebooks test

clean:
	rm -f data/processed/modeling_data.csv artifacts/* reports/figures/*.png
