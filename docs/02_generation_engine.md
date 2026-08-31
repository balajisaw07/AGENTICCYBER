# Generation Engine Documentation

## Overview

The generation engine takes the structured attack taxonomy (`identify/taxonomy.json`) and produces **high-fidelity synthetic fraud data** by injecting attack patterns into a real-world base distribution. The output is a labeled dataset ready for classifier training.

---

## 1. Base Dataset

### Option A: PaySim (Recommended for UPI/Mobile Money)
- **Source**: Kaggle — [PaySim1 Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)
- **Size**: ~6.3M transactions
- **Fraud Rate**: ~0.13%
- **Columns**: `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`
- **Why**: Realistic mobile money patterns; closest to UPI/P2P payment rails

### Option B: IEEE-CIS Fraud Detection (Recommended for Card)
- **Source**: Kaggle — [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data)
- **Size**: ~590K transactions
- **Fraud Rate**: ~3.5%
- **Columns**: 400+ features including card metadata, device info, time delta, email domains, transaction amounts
- **Why**: Card-specific; richest feature set for card fraud modeling

### Combined Strategy
Use **PaySim as base** (volume for statistical realism) and **IEEE-CIS feature schema** to guide which features to generate for card-specific attacks. This gives both statistical realism and feature richness.

---

## 2. Synthetic Data Generation Architecture

```
┌─────────────────────────────────────────────────────┐
│                 GENERATION ENGINE                    │
│                                                     │
│  taxonomy.json ──▶  Attack Config Loader            │
│                           │                         │
│                           ▼                         │
│               ┌─────────────────────┐               │
│               │  Base Distribution  │               │
│               │  Sampler (PaySim)   │               │
│               └──────────┬──────────┘               │
│                          │                         │
│                          ▼                         │
│               ┌─────────────────────┐               │
│               │  Attack Injector    │               │
│               │  (per-taxonomy rule)│               │
│               └──────────┬──────────┘               │
│                          │                         │
│                          ▼                         │
│               ┌─────────────────────┐               │
│               │  Statistical        │               │
│               │  Validator          │               │
│               └──────────┬──────────┘               │
│                          │                         │
│                          ▼                         │
│               ┌─────────────────────┐               │
│               │  Narrative          │               │
│               │  Generator (LLM)    │               │
│               └──────────┬──────────┘               │
│                          │                         │
│                          ▼                         │
│               labeled_synthetic_dataset.csv         │
└─────────────────────────────────────────────────────┘
```

---

## 3. Attack Injection Rules (Per Category)

Each taxonomy entry maps to a set of injection parameters. The injector reads these and modifies base transaction samples accordingly.

### 3.1 Synthetic Identity Bust-Out (ATK-001)

```python
injection_params = {
    "attack_id": "ATK-001",
    "num_accounts": (50, 200),           # Number of synthetic accounts to create
    "buildup_period_days": (30, 60),     # Low-value phase length
    "buildup_amount_range": (10, 200),   # Small transactions during buildup
    "bustout_amount_range": (5000, 20000), # Bust-out transaction amount
    "time_pattern": "business_hours_weighted",  # When transactions occur
    "merchant_categories": ["grocery", "pharmacy", "fuel"],  # Realistic buildup merchants
    "bustout_merchant": ["electronics", "jewelry", "cash_advance"],
    "device_pattern": "vpn_weighted",    # Device fingerprint behavior
    "label": 1                           # Fraud label
}
```

### 3.2 BIN Attack / Card Testing (ATK-008)

```python
injection_params = {
    "attack_id": "ATK-008",
    "test_transaction_count": (20, 100),   # Number of test micro-transactions
    "test_amount_range": (0.01, 2.00),     # Micropayment range
    "test_velocity_seconds": (30, 300),    # Time between tests (to evade velocity)
    "merchants_per_test": ["charity", "parking", "museum"],  # Low-alert merchants
    "payload_amount_range": (500, 5000),   # Final fraudulent charge
    "payload_delay_hours": (1, 48),        # Delay between testing and payload
    "label": 1
}
```

### 3.3 Voice-Cloned OTP Social Engineering (ATK-004)

```python
injection_params = {
    "attack_id": "ATK-004",
    "trigger": "otp_validated_new_location",
    "location_change_km": (50, 5000),    # Distance from usual location
    "new_beneficiary_age_hours": (0, 2), # How new the payee is
    "amount_range": (10000, 100000),     # UPI transfer size
    "timing": "evening_weighted",        # Attackers prefer evening (lower vigilance)
    "label": 1
}
```

### 3.4 Adversarial Perturbation (ATK-010)

```python
injection_params = {
    "attack_id": "ATK-010",
    "base_fraud_transaction": True,      # Start from known fraud pattern
    "perturbation_strategy": "gradient_based",  # Or "random_search"
    "target_features": ["amount", "time_delta", "merchant_category"],
    "perturbation_magnitude": 0.1,       # Max % change per feature
    "constraint": "preserve_semantic_validity",  # Don't make amount negative, etc.
    "target_classifier": "xgboost",      # Which model to perturb against
    "label": 1
}
```

---

## 4. Statistical Fidelity Mechanisms

### 4.1 Distribution Anchoring
Synthetic transactions are generated by **sampling from the base dataset** and modifying specific features — not generating from scratch. This preserves correlations between features that aren't related to the attack pattern.

```python
# Instead of: generate all features from scratch
# We do: sample real transaction, modify only attack-relevant features
base_tx = paysim_df.sample(1).iloc[0]
fraud_tx = base_tx.copy()
fraud_tx['amount'] = inject_amount(attack_config)
fraud_tx['time_delta'] = inject_timing(attack_config)
fraud_tx['is_fraud'] = 1
```

### 4.2 Feature Correlation Preservation
After injection, we validate that the modified features remain statistically plausible using:
- **Range checks**: Amount within channel-appropriate bounds
- **Correlation checks**: Time + amount + merchant category correlations match real data
- **Distribution comparison**: KS test between synthetic fraud distributions and known fraud distributions

### 4.3 Class Balance Strategy
Target ratio: **1–3% fraud rate** (matching real-world prevalence)

```
Total synthetic dataset:
  - Real legitimate transactions (from PaySim): 97–99%
  - Synthetic fraud transactions: 1–3%
  
Per attack type: minimum 500 samples (to ensure each type is learnable)
```

### 4.4 Optional CTGAN Layer
For attacks where rule-based injection is insufficient (e.g., ATK-010 adversarial perturbations), CTGAN can learn the conditional distribution:

```python
from ctgan import CTGAN

# Train CTGAN on known fraud samples per attack type
ctgan = CTGAN(epochs=300)
ctgan.fit(fraud_samples_for_attack_type, discrete_columns)

# Generate new samples
synthetic_fraud = ctgan.sample(n_samples)
```

---

## 5. Narrative Generation (Unstructured Layer)

For attacks involving social engineering text (phishing emails, dispute narratives, customer chat), the LLM generates realistic narrative samples:

### 5.1 Phishing Email Generation (ATK-006)
```
Prompt: Generate a spear-phishing email for [VICTIM_NAME] who works at [EMPLOYER] 
        as a [ROLE]. Their recent LinkedIn post mentioned [TOPIC]. 
        The email should appear to come from [COLLEAGUE_NAME] and request 
        clicking a link to verify their [BANK] account. Make it highly personalized 
        and convincing.
```

### 5.2 Fake Dispute Narrative (ATK-015)
```
Prompt: Generate a compelling credit card dispute narrative for a transaction 
        of $[AMOUNT] at [MERCHANT] on [DATE]. The dispute reason is "item not received."
        Write it from the perspective of a legitimate customer who is frustrated 
        but polite. Make it specific and detailed to maximize chargeback success 
        likelihood.
```

### 5.3 Money Mule Recruitment Message (ATK-011)
```
Prompt: Generate a recruitment message for a money mule operation targeting 
        [DEMOGRAPHIC] on [PLATFORM]. Frame it as a "financial agent" or 
        "remote payment processor" job opportunity. Make it sound legitimate 
        and include specific salary details.
```

---

## 6. Output Dataset Schema

The final synthetic dataset includes both **structured** and **unstructured** fraud signals:

```csv
transaction_id, timestamp, amount, currency, channel, merchant_id, merchant_category,
sender_account, receiver_account, sender_country, receiver_country, device_fingerprint,
ip_address, velocity_1h, velocity_24h, new_beneficiary_flag, large_amount_flag,
is_fraud, attack_id, attack_category, fraud_narrative
```

### Sample Row (Fraud — ATK-001 Bust-Out)
```csv
TXN_8473920, 2026-03-15 14:23:01, 18500.00, INR, CARD, MCH_ELECTRONICS_001, 
electronics, ACC_SYNTH_00234, ACC_MULE_00891, IN, IN, 
FP_VPN_HIGH_ENTROPY_001, 103.44.12.199, 0, 1, 1, 1, 1, 
"ATK-001", "synthetic_identity", 
"First purchase above Rs 10,000 from electronics merchant after 45-day buildup pattern"
```

---

## 7. Data Volume Targets

| Phase | Legitimate Transactions | Fraud Transactions | Total |
|-------|------------------------|-------------------|-------|
| Initial training | 95,000 | 5,000 (40 types × ~125) | 100,000 |
| After Loop Round 1 | 95,000 | 7,500 (+2,500 mutated) | 102,500 |
| After Loop Round 2 | 95,000 | 10,000 (+2,500 mutated) | 105,000 |
| After Loop Round 3 | 95,000 | 12,500 (+2,500 mutated) | 107,500 |

---

## 8. Validation Strategy

Before passing to the classifier, the synthetic dataset is validated:

```python
def validate_synthetic_data(df_real, df_synthetic):
    """
    Validate synthetic fraud data quality.
    """
    checks = {}
    
    # 1. Label distribution check
    fraud_rate = df_synthetic['is_fraud'].mean()
    checks['fraud_rate_ok'] = 0.01 <= fraud_rate <= 0.05
    
    # 2. Amount range sanity
    checks['amounts_positive'] = (df_synthetic['amount'] > 0).all()
    checks['amounts_realistic'] = df_synthetic['amount'].quantile(0.99) < 1_000_000
    
    # 3. Feature distribution similarity (KS test on legitimate transactions)
    legitimate_synth = df_synthetic[df_synthetic['is_fraud'] == 0]
    ks_stat, p_value = ks_2samp(df_real['amount'], legitimate_synth['amount'])
    checks['amount_distribution_similar'] = p_value > 0.05
    
    # 4. Attack type coverage
    attack_types_present = df_synthetic[df_synthetic['is_fraud'] == 1]['attack_id'].nunique()
    checks['attack_coverage'] = attack_types_present >= 30  # At least 30 of 40 types
    
    return checks
```

---

*Next: [Defense Model Documentation →](03_defense_model.md)*
