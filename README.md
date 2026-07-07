# SED-Agent: Minimal Paper Artifact

This repository is the compact, sanitized artifact accompanying our paper on
multi-agent social-engineering detection and simulation. It combines the
current simulation core with the Web adapter from `new_sed_agent(1)` and a
balanced 20-case evaluation subset.

No API credential, provider endpoint, database credential, local absolute
path, experiment log, or embedding cache is included. Model credentials must
be injected by the deployment environment.

## What is included

- Multi-agent simulation: attacker, victim, evaluator, and prior-pruning agents.
- Business-chain and attack-chain case loading.
- GraphRAG construction and ablation experiment entry points.
- FastAPI/WebSocket paper demo with a browser UI.
- 20 annotated cases: 5 each for intelligence reconnaissance, credential
  takeover, transaction fraud, and penetration/execution chains.

Historical outputs, duplicate datasets, vector caches, Neo4j state, server
logs, archives, bytecode, and desktop-only packaging are intentionally omitted.

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m uvicorn web_app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Dataset browsing works without a model service.
To run model-backed simulations, set `OPENAI_API_KEY` in the deployment
environment. If an OpenAI-compatible gateway is required, set
`OPENAI_BASE_URL` there as well; do not commit either value.

Core experiment entry points:

```bash
python Main_simulation.py
python ablation_experiment_runner.py --dataset-dir data/cases
python graphRAG.py --dataset_dir data/cases
```

## Data

`data/cases` contains only the three files consumed by the runtime for each
case: `case_analysis.json`, `case_analysis_attack_chain.csv`, and
`case_analysis_business_chain.csv`. See `data/README.md` for the summary and
schema-level description.

## Repository layout

```text
data/                         balanced paper subset
info/                         technique and vulnerability knowledge
texture/                      browser-demo visual assets
web_app/                      FastAPI, WebSocket, and static UI
Config.py                     environment-only runtime configuration
Main_simulation.py            core simulation entry point
graphRAG.py                   graph retrieval pipeline
ablation_experiment_runner.py ablation entry point
```

## Reproducibility and responsible use

Generated model outputs may vary across model versions and inference
providers. Record the model name, provider, temperature, and random seed for
each reported run. This artifact is intended for defensive security research,
controlled evaluation, and education. Do not use it to target real people or
organizations.

Before public release, the authors should add the paper citation, repository
URL, author list, and the license selected for both code and data.
