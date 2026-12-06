[![DOI](https://zenodo.org/badge/github/1485893163.svg)](https://doi.org/10.5281/zenodo.24894198)



# AST-Trace
AST-Trace: Claim-level evidence traceability and cross-hierarchy provenance (File -> Module -> Repository) for LLM-based Python code summarization, with reproducible benchmark suites.

# AST-Trace: Claim-Level Evidence Traceability for Hierarchical Repository Code Summarization

**AST-Trace** is a static-analysis-guided framework that links every factual claim in LLM-generated Python repository summaries to canonical Abstract Syntax Tree (AST) symbol identifiers (`file.py::Class.method`) and preserves provenance across `File -> Module -> Repository` aggregation.

## Repository Contents
- `main.py` — End-to-end CLI pipeline for single-repository verifiable documentation (`output/<repo>/documentation.md`).
- `ast_parser.py` & `context_builder.py` — Deterministic AST Symbol Registry (`symbol_registry.json`) and symbol-indexed context builder.
- `summarizer.py` & `hierarchical_summarizer.py` — Schema-constrained JSON claim generation and hierarchical evidence-pool propagation.
- `run_experiments.py` — Reproducible 4-repository benchmark harness (`click`, `requests`, `flask`, `httpx`; 83 files, 1,840 AST symbols).
- `experiment_outputs/experiment_results.json` — Full quantitative metrics and token/latency telemetry.
- `experiment_outputs/human_audit_sample.csv` — Stratified 36-claim semantic entailment audit dataset.

## Quick Start
```bash
pip install google-genai python-dotenv
# Add GEMINI_API_KEY=your_key to .env
python main.py <path_to_python_repo>
python run_experiments.py
