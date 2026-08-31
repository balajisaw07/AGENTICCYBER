# Pillar 1: Identify — Attack Taxonomy Generator

This module generates and manages the GenAI fraud attack taxonomy.

## Files

| File | Purpose |
|------|---------|
| `taxonomy_generator.py` | LLM-driven attack vector generation script |
| `taxonomy_critique.py` | Self-critique, deduplication, and quality scoring |
| `taxonomy.json` | Output: Structured attack taxonomy (40+ vectors) |

## How to Run

```bash
# Generate taxonomy (requires LLM API key in .env)
python identify/taxonomy_generator.py

# Optional: Run critique pass to deduplicate / score quality
python identify/taxonomy_critique.py

# Output is written to: identify/taxonomy.json
```

## Taxonomy JSON Schema

Each entry follows this schema:
```json
{
  "id": "ATK-001",
  "name": "AI-Generated Synthetic Identity for Account Opening",
  "category": "Synthetic Identity Fraud",
  "channel": ["card", "bank_account"],
  "genai_technique": "LLM + GAN face generation",
  "control_bypassed": "KYC identity verification",
  "behavioral_signature": {
    "amount_pattern": "low_value_buildup_then_bustout",
    "velocity_pattern": "normal_buildup_then_high",
    "timing_pattern": "business_hours_weighted",
    "geo_pattern": "vpn_weighted"
  },
  "injection_params": {
    "buildup_period_days": [30, 60],
    "buildup_amount_range": [10, 200],
    "bustout_amount_range": [5000, 20000],
    "merchant_categories_buildup": ["grocery", "pharmacy", "fuel"],
    "merchant_categories_bustout": ["electronics", "jewelry"],
    "device_pattern": "vpn_weighted"
  },
  "real_world_grounding": "Synthetic identity fraud cost US banks $6B in 2023 (FRB)",
  "detection_difficulty": "High",
  "evasion_characteristics": "Behavior mimics legitimate credit-building customers"
}
```

## Full taxonomy documentation: [../docs/01_attack_taxonomy.md](../docs/01_attack_taxonomy.md)
