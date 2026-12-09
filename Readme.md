# ⚡ QuillAI — Autonomous Data Analysis Agent

An autonomous AI agent that takes a natural language goal and a dataset, plans a multi-step analysis, writes and executes Python code, self-corrects errors, and produces a verified report — with a full scientific evaluation framework.

* **Tested across 4 datasets · 32 tasks · 81% avg confidence · 24 self-corrections tracked**
* [View full evaluation report](https://AdiShirsath.github.io/QuillAI/results.html)

* Want to see agent in action please watch the demo

[![Demo](https://img.youtube.com/vi/T2nJOsYYIxo/0.jpg)](https://youtu.be/T2nJOsYYIxo)
---

## Architecture

![QuillAI Architecture](assets/architecture.svg)

---

## Key Technical Features

### Plan-first architecture
Before executing anything, creates a structured plan: ordered steps with explicit types (`THINK` / `CODE` / `ANALYZE` / `VALIDATE` / `SUMMARIZE`), rationale for each step, and a dependency graph. This separates thinking from doing.

### Self-correction loop
```
Write code → Execute in sandbox → [Error?] → Fix code → Retry (up to MAX_RETRIES_PER_STEP)
                    ↓ [Success]
              Interpret output → Update state
```
Every code failure feeds the full error message and data schema back to the LLM to generate a fix (`MAX_RETRIES_PER_STEP`, default 2). Self-corrections are tracked as an evaluation metric. The most common fix: `KeyError` on column names where the LLM writes `df['MonthlyCharges']` but the column is `df['monthly_charges']`.

### Sandboxed code execution + guardrails
- **Static policy (always on):** AST analysis before any execution blocks dangerous imports and calls (`os`, `subprocess`, `socket`, `pickle`, file/env/network access, introspection). Imports are stripped, so generated code only sees pre-injected names (pandas, numpy, sklearn, scipy, matplotlib, seaborn).
- **Guarded builtins + timeout:** SIGALRM kills runaway code (a trace-based deadline is used off the main thread). Captures stdout, matplotlib figures (base64 PNG) and DataFrames.
- **Optional LLM layer:** `ENABLE_NEMO_GUARDRAILS=true` adds a [NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) `self check input` rail (config in `src/tools/guardrails_config/`), or `ENABLE_LLM_GUARDRAIL=true` for a plain LLM judge. These can only add blocks and fail closed; the static policy stays authoritative.
- **Audit log:** every guardrail decision is appended to `data/audit/audit_log.jsonl`.

### Multi-provider LLM (free tiers)
Switch with one line in `.env`: `LLM_PROVIDER=groq | mistral | gemini`. Each provider has a default model (`GROQ_MODEL`, `MISTRAL_MODEL`, `GEMINI_MODEL`); `PLANNER_MODEL` / `EXECUTOR_MODEL` / `EVALUATOR_MODEL` are optional per-role overrides. Calls retry on 429s, and token usage is tracked per run.

### Two-tier memory
- **Working memory (Redis):** per-task scratchpad — findings, step outputs, retry counters. TTL 2 hours, auto-cleaned. Falls back to in-memory if Redis is unavailable.
- **Episodic memory (ChromaDB):** optional (`ENABLE_EPISODIC_MEMORY`, default on); persists across tasks — successful code patterns, error resolutions, past task summaries. Queried at task start to inject relevant past experience.

### Adaptive replanning
After each step the agent checks: ≥2 consecutive failures, or confidence < 0.3? If either is true, the Planner is called again with the current state and a revised plan is created for the remaining steps.

### WebSocket streaming
Every agent event is broadcast live. Clients see the plan appear, each step start and complete, and self-corrections in real time — zero polling required.

---

## Evaluation Results

Evaluated across **4 datasets · 32 tasks** on March 20, 2026 (Groq Llama models, before the multi-provider and guardrail changes).

| Metric | Result |
|---|---|
| Total tasks | 32 |
| Fully complete | 11 (34%) |
| Partial (replanned) | 18 (56%) |
| Failed | 3 (9%) |
| Avg confidence | 81% |
| Avg latency | 76s |
| Self-corrections applied | 24 |
| Figures generated | 8 |
| Total key findings | 212 |

**By dataset:**

| Dataset | Tasks | Avg confidence | Notes |
|---|---|---|---|
| Breast cancer UCI | 8 | 85% | Best overall accuracy |
| Telco churn | 9 | 80% | Most self-corrections |
| Tips (seaborn) | 8 | 82% | Fastest avg latency |
| Titanic | 7 | 78% | Most replanning triggered |

---

## Tech Stack

| Layer | Technology                      |
|---|---------------------------------|
| LLM | Groq (default `openai/gpt-oss-20b`), Mistral (`ministral-3b-2512`), Gemini (`gemini-3.5-flash-lite`), selectable via `LLM_PROVIDER` |
| Agent framework | LangChain                       |
| Vector memory | ChromaDB                        |
| Working memory | Redis 7                         |
| Code execution | AST static policy + guarded-builtins sandbox |
| Guardrails | AST policy, optional NeMo Guardrails, JSONL audit log |
| API | FastAPI + WebSocket             |
| Evaluation | Custom LLM-as-judge (7 metrics) |
| Goal suggester | `test_data/goal_suggester.py` (Groq free API) |

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/AdiShirsath/quillai
cd quillai

conda create -n auto_agent python=3.11
conda activate auto_agent

pip install -r requirements.txt
pip install -e .          # installs `src` as a package (pyproject.toml)

# 2. Configure
cp .env.example .env
# Set LLM_PROVIDER (groq | mistral | gemini) and the matching API key in .env

# 3. Start Redis (optional: falls back to in-memory if unavailable)
brew services start redis
redis-cli ping

# 4. Start API server
uvicorn src.server.main:app --reload --reload-dir src --log-level info

# 5. Run demo (generates synthetic data automatically)
python demo.py

# 6. Run the tests (no API key needed; the LLM is faked)
pytest -q
```

---

## Services:

- Landing page: `http://localhost:8000/`
- API docs (hit each endpoint): `http://localhost:8000/docs`
- Dashboard (upload a file + goal, runs the whole flow): `http://localhost:8000/dashboard`
- WebSocket tester: `http://localhost:8000/ws-test`

---

## API Usage
---
* For detailed usage of endpoints checkout [API.md](docs/API.md)

## Limits & config

| Setting | Default | Meaning |
|---|---|---|
| `MAX_CONCURRENT_TASKS` | 2 | Extra analyses get `429 Server is busy` |
| `MAX_UPLOAD_MB` | 10 | Larger uploads get `413` |
| `MAX_RETRIES_PER_STEP` | 2 | Self-correction attempts per step |
| `ENABLE_EPISODIC_MEMORY` | true | Turn off to skip ChromaDB (saves RAM) |
| `ENABLE_NEMO_GUARDRAILS` / `ENABLE_LLM_GUARDRAIL` | false | Optional LLM guardrail layer |

See `.env.example` for every variable. Free tiers are rate-limited (Groq `gpt-oss-20b` allows ~8,000 tokens/min), and a typical analysis uses roughly 15–19k tokens, so expect some 429 retries.

## Quick reference

| Method | Endpoint | What it does |
|---|---|---|
| `GET` | `/health` | Server, Redis, active model and running-analyses status |
| `POST` | `/upload` | Upload a data file → get `file_key` |
| `POST` | `/analyze` | Start analysis → get `task_id` (async) |
| `GET` | `/task/{task_id}` | Check status or get final result |
| `WS` | `/ws/{task_id}` | Stream live agent events |
| `POST` | `/analyze/sync` | Run analysis and wait for result |
| `GET` | `/memory/stats` | Inspect ChromaDB episodic memory |

---


## Example Datasets

| Dataset | Rows | Example goal |
|---|---|---|
| Telco churn | 7,043 | "Find top 3 churn drivers and build a predictive model" |
| Breast cancer UCI | 569 | "Which features best separate malignant from benign tumors?" |
| Superstore sales | 9,994 | "Which product categories lose money and why?" |
| Titanic | 891 | "What factors best predict survival? Build a classifier." |

```bash
# Download Telco churn (no Kaggle login needed)
curl -L "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" \
     -o data/telco_churn.csv
```
Then upload it on the dashboard (`/dashboard`), or run the batch script in `test_data/test_with_datasets.py`. `test_data/smoke_test.py` is an end-to-end check against a running server (`BASE_URL=... python test_data/smoke_test.py`).

---

## Evaluation Framework

7 metrics measured per task:

| Metric | Type | Measures |
|---|---|---|
| Task completion rate | Deterministic | Did it reach COMPLETED status? |
| Step success rate | Deterministic | % of steps that succeeded |
| Self-correction success | Deterministic | Did corrections actually fix the error? |
| Answer quality | LLM judge (0–1) | Is the answer comprehensive and specific? |
| Plan quality | LLM judge (0–1) | Was the plan appropriate for the goal? |
| Plan efficiency | Deterministic | Useful steps / total steps |
| Answer grounding | LLM judge (0–1) | Are claims based on actual data? |

Run evaluation on your own test set:

```python
from src.tools.agent_evaluator import AgentEvaluator

evaluator = AgentEvaluator(run_name="my_run")
result = evaluator.evaluate_task(report, state)   # one run
# evaluator.evaluate_batch(...) for a set of runs
```

---

## Requirements

- Python 3.11
- Redis (optional; in-memory fallback)
- One free API key: Groq (console.groq.com), Mistral (console.mistral.ai) or Gemini (aistudio.google.com)
