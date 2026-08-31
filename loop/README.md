# Loop — Adversarial Feedback Orchestrator

This module runs the adversarial loop: train → detect → analyze false negatives → mutate → retrain.

## Files

| File | Purpose |
|------|---------|
| `loop_orchestrator.py` | Orchestrates all loop rounds end-to-end |
| `false_negative_analyzer.py` | Extracts attacks that evaded detection |
| `attack_mutator.py` | LLM-based attack mutation for harder variants |
| `loop_results.csv` | Metrics per round (PR-AUC, F1, FPR, FN count) |

## How to Run

```bash
# Run full 3-round adversarial loop
python loop/loop_orchestrator.py --rounds 3

# Run single loop step manually
python loop/loop_orchestrator.py --rounds 1 --start-from-round 2

# View results
cat loop/loop_results.csv
```

## Expected Output

```
round,pr_auc,f1,precision,recall,fpr,false_negatives_count
0,0.871,0.812,0.784,0.843,0.032,784
1,0.889,0.831,0.801,0.864,0.027,680
2,0.904,0.851,0.824,0.880,0.023,600
3,0.917,0.868,0.841,0.896,0.019,520
```

## Full documentation: [../docs/04_feedback_loop.md](../docs/04_feedback_loop.md)
