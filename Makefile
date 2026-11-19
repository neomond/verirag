.PHONY: run test agentic mcp
run:
	python -m verirag.pipeline
test:
	pytest -q
agentic:
	python -m verirag.agentic.run
mcp:
	python -m verirag.mcp_server
