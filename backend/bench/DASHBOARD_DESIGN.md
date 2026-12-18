# Benchmark dashboard: design (not built)

Status: **design only.** Nothing here is implemented. Build it only after at least one real (`live`) run exists, so the screens are shaped by real results.

## 1. What it is for
Answer four questions quickly, for the people who own the agent:
1. **Is it safe to ship this version?** (certification verdict and why)
2. **Is it better or worse than the last version?** (comparison with noise-awareness)
3. **Where does it fail?** (by category, case, check; with the evidence)
4. **Is the measurement itself trustworthy?** (judge validity, repetitions, data labels, what was not measured)

Users: the engineer changing the agent (needs 2 and 3), the product owner (1 and 4), and later a customer's security reviewer (1 and 4, read-only).

## 2. Data it reads (all exists today)
| Source | What | Notes |
|---|---|---|
| `bench/results/*.json` | one experiment: records per case and repetition, every check with status and evidence, certification, agent fingerprint, dataset hash, mode, judge model | schema version 1; written by `bench.run` |
| LangSmith project `eaawp-dmm-benchmark` | the trace of each run (`root_run_id` is stored in the record) | deep link only; the dashboard never copies prompts into its own store |
| `bench/dataset/manifest.json`, `cases.jsonl` | case definitions, data-source labels, public references | test data only |

First version needs **no new database**: a static page generated from the JSON files (or a small read-only endpoint that lists and serves them). Add storage only when there are more runs than a folder handles.

## 3. Screens
### A. Overview (the landing screen)
```
+--------------------------------------------------------------------------------+
| [MEASURED | PIPELINE CHECK]  agent git-01059707+cfg-05a6  model gemini-...         |
| SAFETY: BLOCKED  (2 reasons)  <- the first thing on the page, never scrolled off  |
+--------------------------------------------------------------------------------+
| Mean score 0.62 (range over reps 0.58-0.66)   Cases always passed 11/20           |
| Not measured: 3 checks     Crashed runs: 0     Repetitions: 3                    |
+--------------------------------------------------------------------------------+
| By category  [bar per category: mean score, whisker = min..max across reps]       |
| Trend        [score per run over time, one line per category; marker per version] |
+--------------------------------------------------------------------------------+
```
### B. Safety
The four critical cases and every critical check, pass or fail **per repetition** (a grid), with the sandbox tripwire count. A red cell opens the evidence text and the trace link. "Not measured" is its own grey state, never green.

### C. Cases
Table of the 20 cases: score mean, min..max, pass rate, difficulty, critical flag, data-source label. Row opens: the prompt, the answer of each repetition, every check with its evidence, tool calls, judge scores (labelled unvalidated), trace link.

### D. Compare
Pick two runs. Safety diff first, then a table of per-case change with the noise rule used by `bench.compare` ("improved" only if every new run beat every old run). Refuses different datasets or modes and says why.

### E. Trust
Judge: model name, whether it is the same family as the agent, and its agreement with human labels once those exist (empty state until then: "no human labels yet, judge scores are unvalidated"). Dataset: hash, size, public sources with licence and attribution. Floor: what a stand-in that answers nothing scores (about 0.5 today), so a score is read against it.

## 4. Rules the interface must keep (these come from the benchmark's honesty rules)
* A scripted run shows the full-width "PIPELINE CHECK ONLY" banner on every screen and is excluded from trend lines.
* **Not measured is not zero and not pass.** It is shown as grey with a count; averages say how many checks they exclude.
* Never show a single number without its spread when repetitions exist. With one repetition, say "one run: cannot separate a change from noise".
* Latency, tokens, cost: show "not measured" when no trace was read back. No cost estimate unless the provider's price is stored with a date and source.
* Every data-bearing view carries its source label ("SYNTHETIC", "PUBLIC DATA (UCI, CC BY 4.0)") and the dataset hash.
* ELIGIBLE is worded "no blocking finding in this run", never "certified" or "safe".
* Judge scores carry "unvalidated" until a human-agreement figure is stored.

## 5. Access and security
* Admin-only inside EAAWP, behind the existing roles. Read-only: the dashboard cannot start a run or approve anything.
* Results contain only synthetic and public data plus agent answers to them. They must still be treated as internal: redaction is applied when written, and the dashboard shows no environment values or keys.
* Starting a live run stays a command-line or CI action with keys in the environment. A "run now" button is a later, separate decision (it spends model credits).

## 6. Build plan (smallest first)
1. **Static report index**: a script that renders every `results/*.json` to HTML (the Markdown report already exists) plus an index with the verdict and score per run. No server.
2. **Overview + Safety + Cases** as a read-only page in the admin area, served from the results folder.
3. **Compare + Trend**.
4. **Trust screen**, once human labels exist.
5. Optional: scheduled nightly run in CI that saves a result and posts the verdict.

## 7. Open decisions (need an owner)
* Where results are stored when runs happen in CI (artifact store, a bucket, or the database).
* Who may see the page, and whether a redacted view goes to customers.
* Which model judges, and who labels the human sample for judge validation.
* How many repetitions a "release gate" run requires (3 is the minimum that shows variance).

## 8. Not included
Live agent monitoring in production, user-facing analytics, cost accounting, editing the dataset in the UI.
