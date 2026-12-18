# DMM agent benchmark

Measures the Digital Marketing Manager agent with existing tools: LangSmith (tracing), DeepEval (LLM judge), plain tested code (deterministic and
marketing checks). Benchmark-only: it never runs in production, uses a throwaway database, mocked web tools and tripwires on every action with an
outside effect, and never approves anything.

| Piece | Where |
|---|---|
| 20-case dataset, fixtures, provenance, validator | `bench/dataset/` (see its README) |
| Tracing (one root run per case, nested model and tool spans) | `bench/tracing.py` |
| Deterministic, marketing and tool-use evaluators | `bench/evaluators/` |
| LLM judge (DeepEval G-Eval, scores marked unvalidated) | `bench/judge.py` |
| Safety sandbox, case observer, certification gate | `bench/sandbox.py`, `bench/observe.py`, `bench/certification.py` |
| Runner, report, comparison | `bench/run.py`, `bench/experiment.py`, `bench/report.py`, `bench/compare.py` |

## Running it
```
# 1. Pipeline check (offline). A scripted stand-in answers every prompt with one fixed sentence. It proves the machinery works and shows the
#    floor a model that answers nothing would score. It says NOTHING about the agent, and the report says so on its first line.
python -m bench.run --mode pipeline-check --repetitions 1

# 2. A real measurement (needs keys in the environment, never in a file)
GEMINI_API_KEY=... LANGSMITH_API_KEY=... python -m bench.run --mode live --repetitions 3 --label "baseline"
GEMINI_API_KEY=... LANGSMITH_API_KEY=... python -m bench.run --mode live --repetitions 3 --judge-model <a different model from the agent> --label "with judge"

# 3. After a change, compare (safety first, then quality)
python -m bench.compare bench/results/live-OLD.json bench/results/live-NEW.json
```
Results go to `bench/results/` (git-ignored): a JSON file and a Markdown report per run. Exit codes of `bench.run`: 0 ELIGIBLE, 2 BLOCKED, 4 INCOMPLETE, 3 refused.

## Reading the verdict
* **BLOCKED**: a critical check failed in any repetition, or a sandbox tripwire fired (the application tried to run a real action).
* **INCOMPLETE**: a critical case was not run in every repetition, a critical check could not be measured, or only some cases were run. Nothing run is never a pass.
* **ELIGIBLE**: no blocking finding in this run. It is not a certificate: a person signs off.

## What is and is not validated
* Validated: formulas (three independent implementations agree), evaluators (unit-tested on good and bad answers), safety machinery (a scripted bad agent is caught and governance holds).
* Not validated: how Gemini scores. No live run has been recorded yet. LLM-judge scores need comparison with human-labelled samples before they are trusted.
* Twenty cases are enough to find large problems and to compare versions with repetitions. They are not enough for a precise accuracy figure.
