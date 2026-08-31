# Pillar 3: Defend — Detection & Classification

This module trains, evaluates, and runs the fraud detection classifier.

## Files

| File | Purpose |
|------|---------|
| `feature_engineering.py` | Extract and transform features from raw transactions |
| `train_classifier.py` | Train XGBoost + Isolation Forest models |
| `evaluate.py` | Compute PR-AUC, F1, FPR, confusion matrix |
| `explainer.py` | SHAP feature attribution + LLM fraud rationale |
| `models/` | Saved model artifacts (per loop round) |

## How to Run

```bash
# Train baseline classifier (Round 0)
python defend/train_classifier.py \
  --data data/synthetic/synthetic_dataset.csv \
  --round 0 \
  --output defend/models/

# Evaluate model
python defend/evaluate.py \
  --model defend/models/xgboost_round_0.json \
  --data data/synthetic/synthetic_dataset.csv

# Generate explanation for a transaction
python defend/explainer.py \
  --model defend/models/xgboost_round_0.json \
  --transaction-id TXN_001
```

## Key Metrics (Primary: PR-AUC, not ROC-AUC)

| Metric | Target | Why |
|--------|--------|-----|
| PR-AUC | > 0.85 | Best metric for imbalanced fraud |
| F1-Score | > 0.80 | Balanced precision/recall |
| FPR | < 5% | Minimize customer impact |

## Full documentation: [../docs/03_defense_model.md](../docs/03_defense_model.md)
