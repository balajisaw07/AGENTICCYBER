# Pillar 2: Generate — Synthetic Attack Data Engine

This module produces high-fidelity synthetic fraud data by injecting attack patterns into real base distributions.

## Files

| File | Purpose |
|------|---------|
| `base_loader.py` | Load and preprocess PaySim / IEEE-CIS base datasets |
| `attack_injector.py` | Inject attack patterns into base transactions |
| `narrative_generator.py` | LLM-generated fraud narratives (phishing, dispute text) |
| `synthetic_dataset.py` | Orchestrate full pipeline → output labeled dataset |

## How to Run

```bash
# Step 1: Download PaySim from Kaggle and place in data/raw/paysim.csv
# (see data/README.md for download instructions)

# Step 2: Run full generation pipeline
python generate/synthetic_dataset.py \
  --base-dataset data/raw/paysim.csv \
  --taxonomy identify/taxonomy.json \
  --output data/synthetic/synthetic_dataset.csv \
  --n-per-attack 125 \
  --with-narratives

# Output: data/synthetic/synthetic_dataset.csv (~100K rows)
```

## Output Schema

```csv
transaction_id, timestamp, amount, currency, channel, merchant_category,
sender_account, receiver_account, sender_country, receiver_country,
device_fingerprint, ip_address, velocity_1h, velocity_24h,
new_beneficiary_flag, hour_of_day, day_of_week, amount_zscore,
sender_age_days, cross_border_flag, is_fraud, attack_id, attack_category,
fraud_narrative
```

## Full documentation: [../docs/02_generation_engine.md](../docs/02_generation_engine.md)
