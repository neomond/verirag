.PHONY: run test
run:
	python -m verirag.pipeline
test:
	pytest -q
