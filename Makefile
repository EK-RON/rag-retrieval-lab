.PHONY: help install run ask test clean

help:
	@echo "install  install dependencies"
	@echo "run      full evaluation: retrievers, chunking experiment, figures"
	@echo "ask      ask a question   (make ask Q='how do I write a docstring?')"
	@echo "test     run the test suite (no network, no API key)"

install:
	pip install -r requirements.txt

run:
	python -m src.pipeline

ask:
	python -m src.pipeline --ask "$(Q)"

test:
	python -m pytest -q

clean:
	rm -rf data/index/* reports/*.md reports/*.csv reports/figures/*.png
