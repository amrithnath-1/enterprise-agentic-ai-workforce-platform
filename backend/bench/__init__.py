"""
EAAWP agent benchmark (offline tooling).

Nothing in ``app/`` imports this package, and nothing here runs inside the deployed service: it drives the real agent
in-process against an isolated database with synthetic data, traces each case to LangSmith, and scores the result.
Benchmark-only dependencies live in requirements-bench.txt, never in requirements.txt.
"""
