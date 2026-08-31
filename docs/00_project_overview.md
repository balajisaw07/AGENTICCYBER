# Project Overview — Architecture & Design Decisions

## 1. Problem Statement

Payment fraud is evolving. Traditional rule-based systems and even first-generation ML detectors are increasingly vulnerable to **GenAI-powered attacks** — where adversaries use large language models, deepfakes, voice cloning, and generative adversarial networks to craft attacks that look indistinguishable from legitimate behavior.

The challenge is twofold:
1. **Labeled fraud data for new GenAI attack types doesn't exist yet** — you can't train a detector on attacks that haven't happened at scale.
2. **Static defenses become stale** — a model trained once gets defeated by attackers who adapt.

This system addresses both by **generating the attacks itself** and **continuously hardening the defense through self-play**.

---

## 2. Core Design Philosophy

### 2.1 The Adversarial Loop

Most fraud detection systems are trained once on historical data and deployed. The critical insight here is that **GenAI-powered fraud is adaptive** — an attacker who gets flagged will modify their approach. Our system mirrors this:

```
Round N:
  ├── Generate attack batch from taxonomy
  ├── Run classifier → get false negatives (attacks that slipped through)
  ├── Feed false negatives to LLM mutator → new attack variants
  └── Round N+1: train classifier on augmented data including variants
```

This produces a classifier that has, in simulation, been battle-hardened against adaptive adversaries — not just the first-generation attack.

### 2.2 Taxonomy-Driven Generation

The attack taxonomy is not just a document — it's **structured JSON that directly parameterizes the generator**. Each taxonomy entry contains:
- `channel`: payment rail (UPI/card/wallet/BNPL/P2P)
- `genai_technique`: what GenAI capability the attacker uses
- `behavioral_signature`: what statistical patterns this attack creates in transaction data
- `evasion_characteristics`: why it's hard to detect

This means adding a new attack type automatically makes it available to the generator — the system is extensible by design.

### 2.3 Fidelity Over Volume

Rather than generating millions of random synthetic transactions, we prioritize **statistical fidelity**:
- Anchor all synthetic data to the real base distribution (PaySim/IEEE-CIS)
- Match amount distributions, velocity patterns, and temporal signatures to real fraud patterns
- Generate both structured (transaction features) and unstructured (fraud narratives) data

---

## 3. Technology Choices

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Taxonomy Generation | LLM (GPT-4o / Claude 3.5) via API | No fine-tuning needed; few-shot prompting with MITRE-style schema is sufficient |
| Attack Simulation | Rule-based injector + CTGAN (optional) | Rule-based is fast and interpretable; CTGAN adds statistical realism if time permits |
| Classifier | XGBoost / LightGBM | Standard for tabular fraud; fast to train and retrain each loop round; strong baseline |
| Anomaly Detection | Isolation Forest | Catches novel attacks with no labeled precedent |
| Explainability | SHAP + LLM reasoning | SHAP gives feature attribution; LLM makes it human-readable for analysts |
| Backend API | FastAPI | Async, fast, auto-generates OpenAPI docs |
| Frontend | Vanilla HTML/JS/CSS | No build toolchain needed; works anywhere |
| LLM Integration | OpenAI API / Anthropic API | Prompt-based, no training required |

---

## 4. Judging Rubric Mapping

| Judging Criterion | How We Address It |
|-------------------|-------------------|
| **Diversity of attacks** | Taxonomy generator produces 25–40 vectors across 6+ channels, grounded in real fraud typologies |
| **Fidelity of synthetic data** | Real base dataset (PaySim) + statistical distribution matching + CTGAN option |
| **Detection efficacy** | XGBoost with full metrics: F1, PR-AUC, FPR, confusion matrix |
| **Novelty** | Adversarial feedback loop — attacks that evade become training data for next round |
| **Real-world feasibility** | Explainability layer, latency analysis, integration discussion in docs |

---

## 5. Key Design Decisions & Trade-offs

### Decision 1: Rule-based injector vs. full generative model
**Choice**: Rule-based first, CTGAN optional  
**Rationale**: Given the 6-day deadline, a well-parameterized rule-based injector delivers higher fidelity than a hastily trained generative model. CTGAN is added as a stretch goal.

### Decision 2: XGBoost vs. deep learning
**Choice**: XGBoost (primary) + Isolation Forest (secondary)  
**Rationale**: Deep learning models take longer to train and tune. XGBoost trains in seconds, delivers competitive performance on tabular data, and allows rapid retraining each loop round — which is essential for the loop mechanic.

### Decision 3: PR-AUC vs. ROC-AUC as primary metric
**Choice**: PR-AUC  
**Rationale**: Fraud datasets are heavily imbalanced (0.1–2% fraud rate). ROC-AUC is misleadingly optimistic on imbalanced data because it accounts for true negatives (which dominate). PR-AUC focuses on the fraud minority class — what actually matters. Reporting this signals statistical sophistication to judges.

### Decision 4: LLM for narrative generation
**Choice**: Include LLM-generated text layer (phishing emails, dispute narratives)  
**Rationale**: Judges are told "across channels, payment rails, social engineering" — social engineering attacks involve text. Generating realistic phishing narratives and fake dispute letters demonstrates multi-modal fidelity.

---

## 6. Data Flow Diagram

```
[PaySim / IEEE-CIS]
        │
        ▼
[Base Distribution]
        │
        ├──────────────────────────────────┐
        │                                  │
        ▼                                  ▼
[Attack Injector] ◀── [taxonomy.json]   [Legitimate transactions]
        │
        ▼
[Synthetic Fraud Dataset]
        │
        ▼
[Feature Engineering]
        │
        ▼
[XGBoost Classifier] ──▶ [Evaluation: F1, PR-AUC, FPR]
        │
        ├── True Positives ──▶ [SHAP + LLM Explainer] ──▶ [Analyst Dashboard]
        │
        └── False Negatives ──▶ [Attack Mutator LLM] ──▶ [New Attack Variants]
                                                                │
                                                                └──▶ [taxonomy.json updated]
                                                                        │
                                                                        └──▶ [Next Round]
```

---

## 7. Scalability Considerations

This is a prototype system — for real-world deployment at Mastercard scale, these would need to be addressed:

1. **Latency**: XGBoost inference is sub-millisecond. LLM explanation layer adds 1–3 seconds, so it would run async/post-hoc for analyst review, not in the critical payment path.
2. **Throughput**: The injection pipeline would need to run on distributed compute (Spark) for production-scale data volumes.
3. **Model Versioning**: Each loop round produces a new model version — MLflow or similar would be needed for governance.
4. **Regulatory**: Synthetic data generation must comply with data minimization and privacy regulations (GDPR/PCI-DSS). Using public datasets sidesteps this in the prototype.

---

*Next: [Attack Taxonomy Documentation →](01_attack_taxonomy.md)*
