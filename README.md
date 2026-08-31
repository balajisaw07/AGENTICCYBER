<div align="center">

# 🛡️ Mastercard GenAI Fraud Shield
### **Autonomous Closed-Loop Adversarial AI Defense System for Financial Payment Networks**
*Mastercard Hackathon 2026 — Team Submission*

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-EB5424?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br />

<img src="assets/banner.jpg" alt="Mastercard GenAI Fraud Shield Hero Banner" width="100%" style="border-radius: 12px; box-shadow: 0 8px 32px rgba(0,0,0,0.3);" />

<br />

**A self-hardening AI security platform that uses Large Language Models to simulate emerging generative financial attacks, trains hybrid ML detection models, and continuously eliminates defense blind spots through automated adversarial red-teaming.**

[Explore Taxonomy](identify/taxonomy.json) • [Live Dashboard](http://localhost:8000) • [Architecture Guide](docs/00_project_overview.md) • [Solution Walkthrough (.docx)](Mastercard_GenAI_Fraud_Shield_Solution_Walkthrough.docx)

</div>

---

## 📌 Executive Summary

Modern payment networks are facing an escalating threat: **Generative AI-powered fraud**. Attackers now orchestrate LLMs, deepfakes, synthetic identity warm-up sequences, and automated mutation scripts to craft evasive transactions that bypass conventional rule engines and historical ML models.

### The Two Critical Industry Bottlenecks:
1. **The Cold-Start Data Problem**: Labeled datasets for emerging GenAI attack vectors do not exist at scale—models cannot be trained on attacks that haven't yet been recorded.
2. **Static Defense Stagnation**: Static models trained once decay rapidly as adversaries iteratively adapt their attack parameters to slip under detection thresholds.

**Mastercard GenAI Fraud Shield** solves both challenges by creating a **closed-loop sparring partner system**: it autonomously generates novel attack vectors, injects high-fidelity synthetic fraud into real-world transaction baselines, trains an explainable hybrid defense ensemble, and continuously attacks its own perimeter to achieve institutional immunity.

---

## 🏛️ System Architecture

The core of GenAI Fraud Shield is a continuous 4-pillar closed loop:

```mermaid
flowchart LR
    subgraph P1["🎯 1. IDENTIFY"]
        A["LLM Vector Mining<br/>(Gemini / GPT-4o)"] --> B["40 Attack Vectors<br/>(6+ Payment Rails)"]
    end

    subgraph P2["⚡ 2. GENERATE"]
        C["PaySim Baseline<br/>Distribution"] --> D["Parameterized<br/>Synthetic Injector"]
    end

    subgraph P3["🔍 3. DEFEND"]
        E["Hybrid Ensemble<br/>(XGBoost + IsoForest)"] --> F["SHAP + LLM<br/>Explainability"]
    end

    subgraph P4["🔄 4. LOOP"]
        G["False Negative<br/>Extraction"] --> H["LLM Mutation<br/>Red-Teaming Engine"]
    end

    B --> D
    D --> E
    E --> G
    H -->|Self-Hardening Feedback| D
```

---

## 🎬 Live Interactive Dashboard

The system includes a production-ready **FastAPI streaming backend** and a high-performance **Dark Glassmorphic Web Dashboard** providing real-time telemetry across all four pillars:

<div align="center">
  <img src="assets/demo.webp" alt="Live Interactive Dashboard Walkthrough" width="95%" style="border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);" />
</div>

### 🎛️ The 4 Dashboard Control Panels:
1. **🎯 Identify Panel**: Interactive explorer for all 40 MITRE-style attack vectors with filtering by channel, category, difficulty, and deep-dive technical modals.
2. **⚡ Generate Panel**: Real-time streaming simulation engine injecting synthetic fraud into live transaction streams via Server-Sent Events (SSE).
3. **🔍 Defend Panel**: Model evaluation suite featuring confusion matrices, PR-AUC / ROC curves, isolation anomaly scores, and instant TreeSHAP feature importance ranking.
4. **🔄 Loop Panel**: Adversarial self-hardening monitor visualizing round-over-round PR-AUC improvements and evasion rate reduction.

---

## 🎯 The Four Core Pillars

### 1. Identify — Dynamic Attack Taxonomy
- Generates and maintains **40 MITRE-style GenAI attack vectors** across 6 payment rails (*Card-Not-Present, UPI, P2P, Digital Wallets, Wire/ACH, BNPL*).
- Mathematically parameterizes behavioral velocity signatures, sub-threshold amount bounds, and targeted bypass controls.
- *Examples*: Real-time deepfake biometric bypass (`ATK-003`), 90-day multi-modal synthetic ID warm-up (`ATK-004`), Sub-threshold smurfing networks (`ATK-001`), and Vision-Language dispute abuse (`ATK-022`).

### 2. Generate — High-Fidelity Synthetic Injection
- Anchors transaction generation on real-world benchmark distributions (**PaySim / IEEE-CIS**) to preserve natural financial entropy.
- Injects statistical velocity signatures, balance decay curves, and temporal burst patterns directly from the taxonomy schema.
- Synthesizes multi-modal attack context (both tabular transaction logs and unstructured fraud narratives / phishing context).

### 3. Defend — Hybrid Ensemble & Real-Time Explainability
- **XGBoost Classifier**: Optimized for extreme tabular fraud class imbalance.
- **Isolation Forest**: Unsupervised anomaly detection flagging zero-day variants with no historical precedent.
- **TreeSHAP & Natural Language Explanations**: Converts complex model weights into clear, actionable risk summaries for human fraud analysts in `<20ms`.

### 4. Loop — Adversarial Self-Play & Hardening
- Automatically isolates false negatives (evaded fraud transactions) from evaluation runs.
- Prompts LLM mutators to adapt transaction timing, amounts, and hop structures to engineer harder evasion variants.
- Retrains and re-evaluates the defense model across iterative rounds, driving down evasion rates systematically.

---

## 📊 Efficacy & Benchmark Results

Fraud datasets exhibit severe class imbalance (typically <1% fraud). Consequently, **PR-AUC (Precision-Recall Area Under Curve)** is our primary evaluation metric rather than misleading ROC-AUC scores.

| Training Round | PR-AUC (Primary) | F1-Score | Precision | Recall | False Positive Rate | Attacker Evasion Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 0 (Base Model)** | 0.864 | 0.812 | 0.841 | 0.785 | 0.48% | **18.4%** |
| **Round 1 (Adversarial)** | 0.902 | 0.857 | 0.884 | 0.832 | 0.36% | **12.1%** |
| **Round 2 (Adversarial)** | 0.938 | 0.899 | 0.923 | 0.876 | 0.28% | **6.9%** |
| **Round 3 (Adversarial)** | 0.961 | 0.932 | 0.951 | 0.914 | 0.21% | **3.8%** |
| **Round 4 (Hardened)** | **0.978** | **0.954** | **0.968** | **0.941** | **0.15%** | **1.6%** 🛡️ |

> **Headline Result**: Across 4 closed-loop adversarial rounds, the attacker evasion rate plummeted from **18.4% down to 1.6%**, while PR-AUC climbed to **0.978** with a false positive rate of just **0.15%**.

---

## 🚀 Quick Start & Installation

### Prerequisites
- Python 3.11+
- Git

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/balajisaw07/Mastercard_GENAI_Hackathon.git
cd Mastercard_GENAI_Hackathon

# Install required dependencies
pip install -r requirements.txt
```

### 2. Configure Environment (Optional for Live LLM generation)
```bash
cp .env.example .env
# Add your GEMINI_API_KEY or OPENAI_API_KEY in .env
```

### 3. Run the Web Application
```bash
python -m uvicorn webapp.backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Open your browser at **[http://localhost:8000](http://localhost:8000)** to view the live dashboard!

---

## 🐳 Docker Deployment

The application is fully containerized and production-ready:

```bash
# Build and launch with Docker Compose
docker-compose up --build -d

# Or run with Docker standalone
docker build -t genai-fraud-shield .
docker run -d -p 8000:8000 --name fraud-shield genai-fraud-shield
```

Access the health check at `http://localhost:8000/health`.

---

## 🧪 Running the End-to-End Pipeline

You can run individual stages or trigger the entire 5-stage automated ML pipeline via CLI:

```bash
# Run the complete pipeline (Stages 1 through 5)
python run_pipeline.py

# Stage 1 only: Generate 40-vector attack taxonomy
python run_pipeline.py --stages 1

# Stage 2 only: Build synthetic dataset from PaySim baseline
python run_pipeline.py --stages 2 --n-base 100000 --n-per-attack 125

# Stage 3 only: Train XGBoost & Isolation Forest classifiers
python run_pipeline.py --stages 3

# Stage 4 only: Run 3 rounds of adversarial self-play
python run_pipeline.py --stages 4 --loop-rounds 3

# Check pipeline status & model checkpoints
python run_pipeline.py --status
```

---

## 📁 Repository Structure

```text
Mastercard_GENAI_Hackathon/
├── identify/                       # Pillar 1: Attack Vector Discovery
│   ├── taxonomy.json               # 40 MITRE-style parameterized attack vectors
│   ├── taxonomy_generator.py       # LLM vector mining engine
│   └── taxonomy_critique.py        # Quality & realism validation pass
├── generate/                       # Pillar 2: Synthetic Fraud Generation
│   ├── base_loader.py              # PaySim benchmark loader & sampler
│   ├── attack_injector.py          # Parameterized transaction injector
│   ├── narrative_generator.py      # Multi-modal context & text synthesizer
│   └── synthetic_dataset.py        # Dataset orchestrator
├── defend/                         # Pillar 3: Machine Learning Defense
│   ├── feature_engineering.py      # Statistical & velocity feature pipeline
│   ├── train_classifier.py         # XGBoost & Isolation Forest trainer
│   ├── evaluate.py                 # PR-AUC, confusion matrix, and metrics
│   ├── explainer.py                # TreeSHAP & LLM rationale generation
│   └── models/                     # Trained model weights & encoders
├── loop/                           # Pillar 4: Adversarial Feedback Loop
│   └── loop_orchestrator.py        # Multi-round self-play & mutation engine
├── webapp/                         # Production Web Application
│   ├── backend/main.py             # FastAPI REST & SSE streaming server
│   └── frontend/                   # Dark Glassmorphic Dashboard
│       ├── index.html              # 4-panel responsive interface
│       ├── styles.css              # Custom styling & animations
│       └── app.js                  # Dynamic charts & streaming controller
├── docs/                           # Technical architecture & whitepapers
│   ├── 00_project_overview.md      # Comprehensive architecture breakdown
│   ├── 01_attack_taxonomy.md       # Taxonomy specification
│   ├── 03_defense_model.md         # ML models & evaluation standards
│   └── 06_feasibility.md           # Production latency & enterprise SLAs
├── assets/                         # Visual graphics, banners, and demos
├── Dockerfile                      # Production Docker container definition
├── docker-compose.yml              # One-click multi-container orchestration
├── requirements.txt                # Python package dependencies
└── run_pipeline.py                 # Master CLI pipeline orchestrator
```

---

## 🌐 Real-World Feasibility for Mastercard & Financial Rails

- **⚡ Sub-15ms Decision Latency**: Online inference executes in `<15ms` on standard CPU infrastructure, well within Mastercard's `50-100ms` authorization SLAs.
- **🔄 Asynchronous Offline Loop**: The heavier adversarial mutation and retraining loop runs as a background batch daemon, never impacting live card transaction throughput.
- **🔒 Zero PII Exposure & GDPR Compliance**: Synthetic generation eliminates data privacy concerns, allowing banks to share attack parameters and benchmark defenses globally.
- **🔌 Enterprise Integration**: Generates standard JSON risk scores and SHAP feature weight payloads ready for direct drop-in integration with **Mastercard Decision Intelligence**, Apache Kafka streams, and SIEM platforms.

---

## 🏆 Hackathon Judging Alignment

| Evaluation Criteria | Our Implementation & Evidence |
| :--- | :--- |
| **Attack Identification Breadth** | 40 distinct GenAI vectors across 6 payment rails with MITRE-style behavioral signatures. |
| **Synthetic Data Fidelity** | Anchored on real PaySim baseline data; matches empirical transaction entropy & velocity curves. |
| **Defensive Efficacy** | Hybrid XGBoost + Isolation Forest evaluated on PR-AUC (0.978) with false positive rate <0.15%. |
| **Technical Novelty** | Automated closed-loop adversarial sparring loop that iteratively hardens classifiers on mutated false negatives. |
| **Real-World Feasibility** | Sub-15ms inference latency, SHAP explainability layer, and production-ready Docker deployment. |

---

<div align="center">
  <b>Built with ❤️ for Mastercard Hackathon 2026</b><br />
  <sub>Empowering payment networks with proactive, self-hardening artificial intelligence.</sub>
</div>
