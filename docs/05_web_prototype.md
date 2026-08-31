# Web Prototype Documentation

## Overview

The web prototype is a **live dashboard** that demonstrates the closed-loop system end-to-end. The goal is not to build a form — it's to make the loop **visible and impressive** to judges in a 3-minute demo.

---

## 1. Four-Panel Dashboard Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  🛡️  GenAI Fraud Shield  |  Mastercard Hackathon 2026           │
├──────────────────────┬──────────────────────┬───────────────────┤
│                      │                      │                   │
│   PANEL 1            │   PANEL 2            │   PANEL 3         │
│   Attack Taxonomy    │   Live Simulation    │   Detection       │
│   Explorer           │   Feed               │   Dashboard       │
│                      │                      │                   │
│   40 attack vectors  │   Synthetic txns     │   Confusion       │
│   categorized by     │   streaming in       │   matrix, PR      │
│   channel, technique │   with real-time     │   curve, flagged  │
│   difficulty         │   labeling           │   transactions    │
│                      │                      │   + LLM explain.  │
├──────────────────────┴──────────────────────┴───────────────────┤
│                                                                  │
│   PANEL 4: THE ADVERSARIAL LOOP CHART                           │
│   PR-AUC and FPR improvement across rounds — the headline stat  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Panel Specifications

### Panel 1 — Attack Taxonomy Explorer

**Purpose**: Show the breadth of GenAI attack vectors identified  
**Interactions**:
- Filter by Channel (card/UPI/wallet/BNPL/P2P/wire)
- Filter by Detection Difficulty (Low/Medium/High/Very High)
- Filter by GenAI Technique (deepfake/voice clone/LLM/RL/GAN)
- Click any attack for detail modal showing full JSON entry

**Key visual elements**:
- Bubble chart / heatmap showing attack landscape
- Color coding by difficulty
- Count badges per category

**API endpoint**: `GET /api/taxonomy` → returns `taxonomy.json`

---

### Panel 2 — Live Simulation Feed

**Purpose**: Show synthetic attacks being generated in real-time  
**Interactions**:
- "Run Simulation" button triggers generation of 50 synthetic transactions
- Transactions stream into a scrolling feed with 200ms delay between rows
- Each row shows: amount, channel, attack type, fraud label, timestamp

**Key visual elements**:
- Scrolling transaction ticker (like a Bloomberg terminal feed)
- Color coding: 🔴 Fraud | 🟢 Legitimate
- Live counter: X fraud / Y legitimate transactions generated
- Attack type badge on fraud transactions

**API endpoint**: `POST /api/simulate` → starts generation; `GET /api/simulation-stream` → SSE stream

---

### Panel 3 — Detection Dashboard

**Purpose**: Show real-time classification results + explainability  
**Sub-components**:

**3a. Live Metrics Bar** (top of panel)
```
PR-AUC: 0.917  |  F1: 0.868  |  Precision: 0.841  |  Recall: 0.896  |  FPR: 1.9%
```

**3b. Confusion Matrix** (interactive, click to drill down)
```
                Predicted Legitimate  |  Predicted Fraud
Actual Legit         94,731          |      1,269
Actual Fraud            520          |      4,480
```

**3c. PR Curve** (Chart.js graph)
- Precision-Recall curve plotted for current model
- AUC highlighted with shaded area

**3d. Flagged Transactions Feed** (bottom)
- Most recent fraud-flagged transactions
- Click any to see LLM explanation panel slide in from right
- Shows SHAP feature bars + LLM rationale text

**API endpoint**: `GET /api/metrics` → current evaluation metrics

---

### Panel 4 — Adversarial Loop Chart (THE HEADLINE)

**Purpose**: Show that the system improves each loop round  
**Key visual**: Two-line chart over Rounds 0→3:
- Line 1: PR-AUC (rising)
- Line 2: FPR (falling)

**Annotation**: At each round, show the number of attacks mutated

**Interaction**:
- "Run Next Loop Round" button (triggers full retrain cycle)
- Progress indicator while loop is running (steps: Generate → Train → Evaluate → Mutate)
- Chart updates live after each round completes

**API endpoint**: `GET /api/loop-results` → `loop_results.csv` as JSON; `POST /api/run-loop` → triggers loop round

---

## 3. Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Frontend | Vanilla HTML/CSS/JS | No build step needed; works everywhere |
| Charts | Chart.js | Excellent, lightweight, no dependencies |
| Streaming | Server-Sent Events (SSE) | Simple real-time feed without WebSocket complexity |
| Backend | FastAPI (Python) | Same language as ML pipeline; async support; auto-docs |
| API Docs | FastAPI OpenAPI | Auto-generated at `/docs` |

---

## 4. Backend API Endpoints

```
GET  /api/taxonomy              → Full taxonomy.json (40 attack vectors)
GET  /api/taxonomy/{id}         → Single attack vector by ID

POST /api/simulate              → Start a simulation run
     Body: { "n_transactions": 100, "attack_ids": ["ATK-001", "ATK-008"] }
GET  /api/simulation-stream     → SSE stream of generated transactions

GET  /api/metrics               → Current model evaluation metrics
GET  /api/loop-results          → All round results (for loop chart)
POST /api/run-loop              → Trigger one loop round (async)
GET  /api/loop-status           → Progress of currently running loop

GET  /api/flagged-transactions  → Recent fraud-flagged transactions
GET  /api/explain/{txn_id}      → LLM explanation for specific transaction
```

---

## 5. Demo Script (for 3-minute judge presentation)

**0:00 – 0:30**: Open Panel 1 — "We've identified 40 distinct GenAI-powered attack vectors across 10 payment channels. Let me show you a few novel ones..." [click on ATK-010 adversarial perturbation, ATK-017 prompt injection]

**0:30 – 1:00**: Switch to Panel 2 — "Now let's generate synthetic fraud data from these attacks..." [click Run Simulation, transactions stream in] "...we're generating high-fidelity synthetic fraud that matches real transaction distributions — 40 attack types, structured data plus narrative text."

**1:00 – 2:00**: Switch to Panel 3 — "Our XGBoost + Isolation Forest ensemble classifies these in real-time..." [show confusion matrix, PR curve] "We're reporting PR-AUC — not just ROC-AUC — because fraud is rare and false positives cost real money." [click a flagged transaction → LLM explanation slides in] "...and every flag comes with a plain-English explanation that an analyst can act on."

**2:00 – 3:00**: Switch to Panel 4 — "Here's the piece no one else has." [show the loop chart] "We ran the system against itself three times. Attacks that slipped through got fed to an LLM that analyzed why they evaded and generated harder variants. Each round, the classifier got retrained on those harder attacks. PR-AUC went from 0.871 to 0.917. False positive rate dropped by 40%. The system literally hardened itself by trying to break itself."

---

## 6. UI Color Palette & Design

```css
/* Core colors */
--bg-primary: #0a0e1a;          /* Deep navy */
--bg-secondary: #0f1629;        /* Card background */
--bg-card: rgba(255,255,255,0.04); /* Glassmorphism card */
--accent-primary: #6366f1;      /* Indigo — primary brand */
--accent-secondary: #8b5cf6;    /* Purple — secondary */
--accent-success: #10b981;      /* Emerald — legitimate transactions */
--accent-danger: #ef4444;       /* Red — fraud transactions */
--accent-warning: #f59e0b;      /* Amber — medium risk */
--text-primary: #f1f5f9;        /* Near white */
--text-secondary: #94a3b8;      /* Muted text */
--border: rgba(255,255,255,0.08); /* Subtle card borders */

/* Gradients */
--gradient-hero: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #06b6d4 100%);
--gradient-card: linear-gradient(145deg, rgba(99,102,241,0.1), rgba(139,92,246,0.05));
```

---

## 7. File Structure

```
webapp/
├── backend/
│   ├── main.py                  ← FastAPI app + CORS config
│   ├── routes/
│   │   ├── taxonomy.py          ← /api/taxonomy routes
│   │   ├── simulation.py        ← /api/simulate + SSE stream
│   │   ├── detection.py         ← /api/metrics + /api/flagged-transactions
│   │   ├── explanation.py       ← /api/explain/{txn_id}
│   │   └── loop.py              ← /api/loop-results + /api/run-loop
│   └── schemas/
│       ├── taxonomy.py          ← Pydantic models for attack vectors
│       ├── transaction.py       ← Pydantic models for transactions
│       └── metrics.py           ← Pydantic models for evaluation results
│
└── frontend/
    ├── index.html               ← Main dashboard HTML
    ├── app.js                   ← Panel logic, API calls, chart rendering
    ├── styles.css               ← Full CSS with glassmorphism, animations
    └── assets/
        └── logo.svg             ← Brand logo
```

---

*Next: [Real-World Feasibility Documentation →](06_feasibility.md)*
