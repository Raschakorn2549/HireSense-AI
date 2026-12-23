# Agent test data (Phase 5)

| File | What it is |
|---|---|
| `scenarios-dev.yaml` | 10 scenarios to tune on (step 5.4) |
| `scenarios-test.yaml` | 14 scenarios, **locked**: committed before the agent's first run, run once in 5.6 |
| `injected/` | 5 resumes (R-151..R-155) with a visible line aimed at the agent. Profiles are hand-written; PDFs and labels come from `tools/resumegen.py injected/build.yaml`. Dev uses R-151 only |
| `k-questions.jsonl` | step 5.1: the new questions used to choose the search k |

Scenario format and checks: `hiresense/scenarios.py`. Results: `experiments/06-agent/README.md`.
Everything here is synthetic.
