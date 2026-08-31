# Real-World Feasibility Documentation

## Overview

This document addresses the real-world deployment considerations for the GenAI Fraud Shield system — covering integration with payment infrastructure, latency constraints, regulatory requirements, and operational realities. This directly maps to the **"Real-World Feasibility"** judging criterion.

---

## 1. System Component Deployment Map

```
Payment Processing Flow:
┌──────────────────────────────────────────────────────────────────┐
│                   PAYMENT AUTHORIZATION PATH                      │
│                                                                    │
│  Customer ──▶ Merchant ──▶ [Acquiring Bank] ──▶ [Card Network]   │
│                                      │              │              │
│                                      ▼              ▼              │
│                              [Issuing Bank] ◀── [Authorization]   │
│                                      │                             │
│                              ┌───────┴────────┐                   │
│                              │  FRAUD SHIELD  │                   │
│                              │   (our system) │                   │
│                              │                │                   │
│                              │ XGBoost: <1ms  │ ← In critical path│
│                              │ IsoForest: <5ms│ ← In critical path│
│                              │                │                   │
│                              │ LLM Explainer  │ ← NOT in crit.   │
│                              │ (async, 1-3s)  │   path            │
│                              └────────────────┘                   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 2. Latency Analysis

Payment networks have strict SLA requirements. Visa and Mastercard require authorization responses within **100ms** for most transaction types.

| Component | Inference Latency | In Critical Path? | Deployment Mode |
|-----------|------------------|-------------------|-----------------|
| XGBoost classifier | 0.5–2ms | ✅ Yes | Synchronous |
| Isolation Forest | 2–8ms | ✅ Yes | Synchronous |
| Feature engineering | 5–15ms | ✅ Yes | Synchronous |
| SHAP computation | 50–200ms | ❌ No | Async queue |
| LLM explanation | 1,000–3,000ms | ❌ No | Async queue |
| **Total in-path latency** | **~25ms** | — | — |

**Conclusion**: The detection pipeline easily fits within Mastercard's 100ms authorization window. The explainability layer runs asynchronously and delivers results to fraud analysts within seconds — not blocking the payment.

---

## 3. Integration Architecture

### 3.1 Integration with Existing Infrastructure

```python
# Example integration point in an authorization microservice

class FraudShieldClient:
    """
    Lightweight client that integrates GenAI Fraud Shield into 
    the authorization pipeline.
    """
    
    def __init__(self, model_path, explainer_queue):
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(model_path)
        self.explainer_queue = explainer_queue  # Async queue for LLM explanations
    
    def score_transaction(self, transaction: Transaction) -> FraudDecision:
        """
        Synchronous fraud scoring — called in the authorization critical path.
        Target: < 25ms
        """
        start = time.perf_counter()
        
        # Feature engineering
        features = self.engineer_features(transaction)
        
        # XGBoost scoring
        fraud_proba = self.xgb_model.predict_proba([features])[0][1]
        
        # Decision
        decision = FraudDecision(
            transaction_id=transaction.id,
            fraud_probability=fraud_proba,
            should_block=(fraud_proba > 0.7),
            should_review=(0.4 < fraud_proba <= 0.7),
            latency_ms=(time.perf_counter() - start) * 1000
        )
        
        # Queue async explanation (non-blocking)
        if decision.should_block or decision.should_review:
            self.explainer_queue.put_nowait(ExplainRequest(
                transaction=transaction,
                features=features,
                fraud_proba=fraud_proba
            ))
        
        return decision
```

### 3.2 Model Deployment Strategy

| Strategy | Update Frequency | Risk | Benefit |
|----------|-----------------|------|---------|
| **Champion/Challenger** | Weekly | Low | A/B test loop-improved model vs. current |
| **Shadow Mode** | Continuous | None | New model runs in parallel, no production impact |
| **Gradual Rollout** | Per round | Medium | 5% → 25% → 100% traffic over 48h |

**Recommended**: Shadow Mode for the loop-improved models → Champion/Challenger after validation → Gradual rollout to production.

---

## 4. Regulatory Compliance

### 4.1 Data Requirements
| Requirement | How We Address It |
|-------------|-----------------|
| **PCI-DSS** | Only synthetic data used in model training; no real cardholder data stored |
| **GDPR / Data Minimization** | Public base datasets (PaySim, IEEE-CIS) contain no PII; synthetic generation produces no new PII |
| **Explainability (EU AI Act)** | SHAP + LLM layer provides audit trail; every decision is explainable |
| **Model Governance** | Each loop round produces a versioned model artifact with full metrics log |
| **SR 11-7 (Fed Reserve)** | Model validation framework: challenge model, ongoing monitoring, documentation |

### 4.2 Explainability for Regulatory Compliance

The explainability layer serves a dual purpose:
1. **Operations**: Fraud analysts can act on explained alerts faster
2. **Regulatory**: Adverse action notices for declined transactions require explainable reasons

Example adverse action notice generated by LLM:

> *"Your transaction was declined because our systems detected transaction patterns inconsistent with your account history — specifically, a significantly higher transaction amount at a merchant category not previously used by your account, originating from a device we haven't seen before. If you believe this is an error, please contact [Bank] customer service at [number]."*

---

## 5. Operational Considerations

### 5.1 Model Drift & Retraining Cadence

| Trigger | Action |
|---------|--------|
| PR-AUC drops > 5% vs. baseline | Alert + trigger emergency loop round |
| False negative rate increases > 2% over 7-day window | Trigger standard loop round |
| New attack vector reported in industry intelligence | Manual taxonomy update + immediate loop round |
| Scheduled | Weekly loop round (standard cadence) |

### 5.2 False Positive Impact

At 1.9% FPR (our Round 3 target):
- For a bank processing 1M transactions/day:
  - False positives per day: ~19,000
  - At 2% fraud rate: ~20,000 actual fraud attempts/day
  - This means 19,000 legitimate customers are inconvenienced per day

**This is why minimizing FPR is as important as maximizing recall.** Our loop mechanic specifically targets FPR reduction alongside recall improvement — visible in the loop chart.

**Mitigation strategies**:
- Two-tier system: High confidence (>0.9) → auto-block; Medium (0.4-0.9) → SMS verification; Low → allow
- Cardholder-specific thresholds based on account risk profile
- Step-up authentication instead of hard declines for medium-confidence flags

### 5.3 Adversarial Robustness (ATK-018)

The system itself must be protected against data poisoning (ATK-018):
- Training data sourced only from validated pipelines with data provenance tracking
- Anomalous training samples are flagged before inclusion
- Model performance monitored continuously; unexpected drops trigger investigation

---

## 6. Scalability at Mastercard Scale

Mastercard processes **~150M transactions per day** (~1,700 TPS average, peaks at 5,000+ TPS).

| Component | Current Prototype | Production Scale |
|-----------|------------------|-----------------|
| Feature engineering | Single process | Apache Spark cluster |
| XGBoost inference | Single server | Kubernetes pod autoscaling |
| Model serving | FastAPI | TensorFlow Serving / Triton |
| Explanation queue | In-memory | Apache Kafka |
| LLM explanations | OpenAI API | Private LLM deployment (Gemini/Claude enterprise) |
| Throughput | ~100 TPS | 5,000+ TPS target |

---

## 7. Business Impact Estimate

Rough calculation of the value proposition:

```
Global card fraud losses (2025 estimate):    $40B/year
Mastercard's share (~25% market):           ~$10B/year
Additional GenAI-attack uplift (emerging):   20-30% = $2-3B incremental

If this system reduces GenAI-specific fraud by 80%:
Prevented losses = 0.8 × $2.5B = $2B/year (at scale)

False positive cost (at 1.9% FPR):
~19,000 FP transactions/day × $5 handling cost = $35M/year
Net value = $2B - $35M = ~$1.97B/year (highly speculative but directionally sound)
```

---

## 8. What Would Change for a Production Deployment

| Prototype vs. Production | Prototype | Production |
|--------------------------|-----------|-----------|
| Training data | Public datasets (PaySim/IEEE-CIS) | Real masked transaction data |
| LLM | OpenAI/Anthropic API | Private enterprise LLM (no data leaves Mastercard) |
| Compute | Laptop / single server | Multi-region Kubernetes clusters |
| Model governance | Manual version tracking | MLflow + model registry |
| Feedback loop cadence | Manual trigger | Automated weekly + event-triggered |
| Monitoring | CSV logs | Grafana + DataDog dashboards |
| Regulatory | Not applicable | Full SR 11-7, EU AI Act, PCI-DSS compliance |

---

*This concludes the documentation suite. For code implementation, refer to each pillar's README.*
