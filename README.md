# GenAI Fraud Shield 🛡️
### Mastercard Hackathon 2026 — Team Submission

> **A closed-loop GenAI fraud detection system** that identifies attack vectors,
> generates synthetic fraud data at scale, and trains a detector — then hardens
> itself by attacking itself with Gemini-mutated variants.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     CLOSED-LOOP PIPELINE                        │
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │ IDENTIFY │───▶│ GENERATE │───▶│  DEFEND  │───▶│   LOOP   │  │
│  │          │    │          │    │          │    │          │  │
│  │ Gemini   │    │ Attack   │    │ XGBoost  │    │ Gemini   │  │
│  │ taxonomy │    │ injector │    │ + IsoFor.│    │ mutator  │  │
│  │ 40 vectors│   │ PaySim/  │    │ SHAP+LLM │    │ hardens  │  │
│  │ 12 cats  │    │ synthetic│    │ explainer│    │ evasions │  │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘  │
│        │               │               │               │        │
│        └───────────────┴───────────────┴───────────────┘       │
│                        feeds back → harder attacks              │
└─────────────────────────────────────────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │    Web Dashboard      │
                    │  (FastAPI + HTML5)    │
                    │  4-panel live UI      │
                    └───────────────────────┘
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python run_pipeline.py
```

This runs all 5 stages:
1. **IDENTIFY** — Gemini generates 40 attack vectors into `identify/taxonomy.json`
2. **GENERATE** — Synthetic fraud dataset built from taxonomy injection_params
3. **DEFEND**   — XGBoost classifier trained, evaluated (PR-AUC primary metric)
4. **LOOP**     — 3 adversarial rounds: false negatives → Gemini mutation → retrain
5. **SERVE**    — FastAPI backend + web dashboard at `webapp/frontend/index.html`

### 3. Individual stages
```bash
# Stage 1 only (taxonomy generation)
python run_pipeline.py --stages 1

# Stage 2 only (generate dataset)
python run_pipeline.py --stages 2 --n-base 100000 --n-per-attack 125

# Stage 3 only (train classifier)
python run_pipeline.py --stages 3

# Stage 4 only (adversarial loop, 3 rounds)
python run_pipeline.py --stages 4 --loop-rounds 3

# Launch dashboard
python run_pipeline.py --stages 5

# Check current status
python run_pipeline.py --status
```

### 4. Run modules directly
```bash
# Generate taxonomy (40 attacks, with critique)
python identify/taxonomy_generator.py --count 40

# Run critique pass on existing taxonomy
python identify/taxonomy_critique.py --threshold 6.5

# Build dataset
python generate/synthetic_dataset.py --n-base 100000 --n-per-attack 125

# Train classifier
python defend/train_classifier.py --round 0

# Run loop
python loop/loop_orchestrator.py --rounds 3

# Start API server
uvicorn webapp.backend.main:app --reload --port 8000
```

---

## Environment Variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *required* | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-1.5-pro` | Gemini model to use |
| `TAXONOMY_TARGET_COUNT` | `40` | Attack vectors to generate |
| `N_SAMPLES_PER_ATTACK` | `125` | Synthetic fraud rows per attack |
| `LOOP_ROUNDS` | `3` | Adversarial loop iterations |
| `FN_THRESHOLD` | `0.30` | Score below = "evaded detection" |
| `PAYSIM_PATH` | `data/raw/paysim.csv` | PaySim CSV location |

---

## Project Structure

```
Mastercard/
├── .env                          # API keys (never commit!)
├── run_pipeline.py               # Master pipeline runner
├── requirements.txt
│
├── identify/                     # Pillar 1: Attack Taxonomy
│   ├── taxonomy_generator.py     # Gemini-powered 40-vector taxonomy
│   ├── taxonomy_critique.py      # Quality scoring + deduplication
│   └── taxonomy.json             # Generated output (after Stage 1)
│
├── generate/                     # Pillar 2: Synthetic Data
│   ├── base_loader.py            # PaySim or Gemini-synthetic base
│   ├── attack_injector.py        # Injects attack patterns from taxonomy
│   ├── narrative_generator.py    # LLM phishing/vishing text generation
│   └── synthetic_dataset.py      # Full pipeline orchestrator
│
├── defend/                       # Pillar 3: Fraud Detector
│   ├── feature_engineering.py    # Feature extraction (24 features)
│   ├── train_classifier.py       # XGBoost + Isolation Forest trainer
│   ├── evaluate.py               # PR-AUC, F1, per-attack breakdown
│   ├── explainer.py              # SHAP + Gemini LLM explanation
│   └── models/                   # Saved model artifacts per round
│
├── loop/                         # Adversarial Feedback Loop
│   └── loop_orchestrator.py      # Full round: generate→train→mutate
│
├── utils/
│   └── llm_client.py             # Singleton Gemini client
│
├── webapp/
│   ├── backend/main.py           # FastAPI — all 4 pillars as REST+SSE
│   └── frontend/
│       ├── index.html            # 4-panel dashboard
│       ├── styles.css            # Glassmorphism dark-mode UI
│       └── app.js                # Dynamic Chart.js + SSE frontend
│
└── data/
    ├── raw/                      # PaySim CSV (download separately)
    ├── synthetic/                # Generated datasets
    └── results/                  # Metrics, loop_results.csv
```

---

## Key Design Decisions

### Why PR-AUC over ROC-AUC?
Fraud datasets are 0.1–3% fraud. ROC-AUC is misleadingly high because it includes
true negatives (the dominant class). PR-AUC focuses on the fraud minority class —
what actually matters operationally.

### Why XGBoost over neural networks?
The adversarial loop requires rapid retraining (seconds not hours). XGBoost
retrains in 30–120s, enabling 3+ loop rounds in a single demo session.

### Why Gemini for everything?
Single API key, best JSON mode support for structured output, handles 40-attack
generation with complex schema validation, and produces high-quality fraud
narratives for social engineering attacks.

### The Loop Differentiator
Most systems: train → deploy → done.
This system: train → find weaknesses → mutate attacks → retrain → harder detection.
PR-AUC improves measurably across rounds — this is the headline result for judges.

---

## Hackathon Judging Criteria

| Criterion | Approach |
|---|---|
| **Breadth/Depth of Attack Identification** | 40 LLM-generated vectors across 12 categories, 8+ channels, 8+ GenAI techniques |
| **High-fidelity Synthetic Data** | Taxonomy injection_params drive statistical distributions; KS test validates realism |
| **Detection Metrics** | PR-AUC (primary), F1, Precision, Recall, FPR per attack type |
| **Novelty** | Adversarial loop with Gemini mutation is the unique differentiator |
| **Feasibility** | SHAP + LLM rationale for every flag; analyst-ready explanations |
| **Web Prototype** | 4-panel live dashboard with SSE streaming + Chart.js visualization |
