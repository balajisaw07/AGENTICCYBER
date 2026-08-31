"""
identify/taxonomy_generator.py

100% Gemini-driven GenAI fraud attack taxonomy generator.
No hardcoded attack names or descriptions -- everything is generated
dynamically by the LLM based on the payment fraud landscape.

Pipeline:
  1. Ask Gemini to discover attack categories dynamically
  2. For each category, generate detailed attack vectors
  3. Self-critique pass to remove duplicates / low quality
  4. Validate schema and save taxonomy.json

Usage:
    python identify/taxonomy_generator.py
    python identify/taxonomy_generator.py --count 40 --no-critique
    python identify/taxonomy_generator.py --resume   (continue interrupted run)
"""

import json
import logging
import os
import sys
import time
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from utils.llm_client import get_llm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("taxonomy_generator")

OUTPUT_PATH = PROJECT_ROOT / "identify" / "taxonomy.json"
CHECKPOINT  = PROJECT_ROOT / "identify" / ".taxonomy_checkpoint.json"

# -- Prompts (NOTE: JSON examples use {{ }} to escape Python .format() braces) -

def build_category_discovery_prompt(target_count: int) -> str:
    return f"""
You are a world-class payment fraud researcher. Identify the major CATEGORIES of
GenAI-powered payment fraud attack vectors that exist today.

Think across:
- All payment rails: card (CP/CNP), UPI, digital wallets, BNPL, P2P, wire transfers, ACH, SWIFT
- All attack surfaces: account opening, authentication, transaction execution, dispute resolution,
  money laundering, AI system manipulation, social engineering
- All GenAI capabilities: LLMs, deepfakes, voice cloning, GANs, diffusion models,
  RL agents, adversarial ML, prompt injection

Return ONLY valid JSON in this exact schema:
{{
  "categories": [
    {{
      "name": "Category Name",
      "description": "What types of attacks this covers",
      "primary_channels": ["card_not_present", "upi"],
      "primary_genai_techniques": ["LLM text generation", "voice cloning"],
      "target_attack_count": 4
    }}
  ],
  "total_attack_count": {target_count},
  "reasoning": "Brief explanation of how you structured the taxonomy"
}}

Requirements:
- Generate between 8 and 12 categories
- total_attack_count across all categories must sum to exactly {target_count}
- Categories must be DISTINCT with minimal overlap
- Cover EMERGING threats that traditional fraud teams have not seen yet
- Include at least one category targeting AI fraud detection systems themselves
- Return ONLY the JSON object, no other text
"""


def build_attack_generation_prompt(
    category_name: str,
    category_description: str,
    channels: str,
    techniques: str,
    count: int,
    existing_ids: list,
    start_id: int,
) -> str:
    existing_str = json.dumps(sorted(existing_ids)) if existing_ids else "none"
    return f"""
You are generating payment fraud attack vectors for a defensive security research taxonomy.
This is for DEFENSIVE purposes only - helping fraud detection teams understand attacks.

CATEGORY: {category_name}
DESCRIPTION: {category_description}
PRIMARY CHANNELS: {channels}
PRIMARY GENAI TECHNIQUES: {techniques}
NUMBER OF ATTACKS TO GENERATE: {count}

Already generated attack IDs (do NOT reuse): {existing_str}
Next available ID sequence: ATK-{start_id:03d} onwards

Generate exactly {count} DISTINCT attack vectors. Each must be:
1. REALISTIC - grounded in how real payment systems work
2. GENAI-POWERED - the GenAI capability is central, not incidental
3. SPECIFIC - injection_params must have concrete numeric values
4. NOVEL - different behavioral signature from every other attack

Return ONLY this JSON (no markdown, no extra text):
{{
  "attacks": [
    {{
      "id": "ATK-{start_id:03d}",
      "name": "Descriptive attack name (10-60 chars)",
      "category": "{category_name}",
      "channels": ["list", "of", "payment", "channels"],
      "genai_technique": "Specific GenAI capability being used",
      "control_bypassed": "The specific fraud control this defeats",
      "behavioral_signature": {{
        "amount_pattern": "Describe transaction amount behavior in detail",
        "velocity_pattern": "Transaction frequency / burst pattern",
        "timing_pattern": "Time-of-day, day-of-week, seasonal patterns",
        "geo_pattern": "Geographic anomalies if applicable",
        "device_pattern": "Device / IP / fingerprint anomalies if applicable"
      }},
      "injection_params": {{
        "description": "Human readable summary for the generator",
        "amount_range_min": 100,
        "amount_range_max": 5000,
        "amount_distribution": "lognormal",
        "velocity_per_hour_min": 1,
        "velocity_per_hour_max": 10,
        "new_beneficiary_probability": 0.8,
        "cross_border_probability": 0.3,
        "night_transaction_probability": 0.2,
        "high_entropy_device_probability": 0.6,
        "buildup_period_days": 0,
        "channels": ["same", "as", "above"],
        "merchant_categories": ["electronics", "transfer"],
        "sender_age_days_max": 365,
        "round_amount_probability": 0.1,
        "special_params": {{}}
      }},
      "real_world_grounding": "Cite specific fraud typologies or documented incidents",
      "detection_difficulty": "Low",
      "evasion_characteristics": "Why ML models struggle to catch this",
      "estimated_annual_loss_usd": "Approximate global annual loss"
    }}
  ]
}}

IMPORTANT: detection_difficulty must be one of: Low, Medium, High, Very High
"""


def build_critique_prompt(attacks_json: str) -> str:
    return f"""
You are a senior fraud detection engineer reviewing GenAI attack vectors.

Review these attacks and return quality assessments.

CRITERIA:
1. Reject if it is a near-duplicate of another attack (same channel + same GenAI technique + similar behavior)
2. Reject if injection_params are too vague (missing numeric ranges)
3. Reject if the GenAI capability is incidental (old fraud + AI label)
4. Score on: realism (1-10), genai_novelty (1-10), specificity (1-10)
5. Keep if overall average score >= 6.0

Return ONLY this JSON:
{{
  "assessments": [
    {{
      "id": "ATK-001",
      "keep": true,
      "realism": 8,
      "genai_novelty": 9,
      "specificity": 7,
      "overall": 8.0,
      "rejection_reason": null,
      "improvement": "Optional suggestion"
    }}
  ]
}}

Attacks to assess:
{attacks_json}
"""


# -- Validation -----------------------------------------------------------------

REQUIRED_FIELDS = [
    "id", "name", "category", "channels", "genai_technique",
    "control_bypassed", "behavioral_signature", "injection_params",
    "real_world_grounding", "detection_difficulty", "evasion_characteristics",
]
REQUIRED_BEHAVIORAL = ["amount_pattern", "velocity_pattern", "timing_pattern"]
VALID_DIFFICULTIES  = {"Low", "Medium", "High", "Very High"}


def validate_attack(atk: dict, existing_ids: set) -> tuple:
    """Returns (is_valid: bool, error_message: str)"""
    for f in REQUIRED_FIELDS:
        if f not in atk:
            return False, f"Missing field: {f}"
    if atk["id"] in existing_ids:
        return False, f"Duplicate ID: {atk['id']}"
    if atk.get("detection_difficulty") not in VALID_DIFFICULTIES:
        atk["detection_difficulty"] = "High"  # Auto-fix instead of rejecting
    sig = atk.get("behavioral_signature", {})
    for k in REQUIRED_BEHAVIORAL:
        if k not in sig or not sig[k]:
            return False, f"behavioral_signature missing: {k}"
    if not isinstance(atk.get("channels"), list) or not atk["channels"]:
        return False, "channels must be non-empty list"
    return True, ""


# -- Core generation -------------------------------------------------------------

def discover_categories(llm, target_count: int) -> list:
    log.info("Discovering attack categories from Gemini...")
    prompt = build_category_discovery_prompt(target_count)
    data   = llm.generate_json(prompt, temperature=0.8)

    categories = data.get("categories", [])
    log.info(f"Discovered {len(categories)} categories:")
    for cat in categories:
        log.info(f"  [{cat.get('target_attack_count', '?')}] {cat['name']}")
    log.info(f"  Reasoning: {data.get('reasoning', '')[:120]}")
    return categories


def generate_for_category(
    llm,
    category: dict,
    existing_ids: set,
    start_id: int,
) -> list:
    name  = category["name"]
    count = category.get("target_attack_count", 4)
    log.info(f"\n  Generating {count} attacks for: {name}")

    prompt = build_attack_generation_prompt(
        category_name        = name,
        category_description = category.get("description", ""),
        channels             = ", ".join(category.get("primary_channels", [])),
        techniques           = ", ".join(category.get("primary_genai_techniques", [])),
        count                = count,
        existing_ids         = sorted(existing_ids),
        start_id             = start_id,
    )

    data       = llm.generate_json(prompt, temperature=0.85)
    raw_attacks = data.get("attacks", [])

    valid   = []
    counter = start_id
    for atk in raw_attacks:
        atk["id"] = f"ATK-{counter:03d}"
        ok, err = validate_attack(atk, existing_ids)
        if not ok:
            log.warning(f"    Skip ATK-{counter:03d}: {err}")
            counter += 1
            continue
        existing_ids.add(atk["id"])
        valid.append(atk)
        counter += 1
        log.info(f"    OK ATK-{atk['id'][-3:]} - {atk['name'][:55]}")

    log.info(f"  -> {len(valid)}/{len(raw_attacks)} valid for: {name}")
    return valid


def critique_attacks(llm, attacks: list, batch_size: int = 8) -> list:
    log.info(f"\nRunning critique pass on {len(attacks)} attacks...")
    kept    = []
    removed = 0

    for i in range(0, len(attacks), batch_size):
        batch  = attacks[i : i + batch_size]
        prompt = build_critique_prompt(json.dumps(batch, indent=2))

        try:
            data        = llm.generate_json(prompt, temperature=0.1)
            assessments = {a["id"]: a for a in data.get("assessments", [])}

            for atk in batch:
                assessment = assessments.get(atk["id"])
                if assessment is None:
                    kept.append(atk)
                    continue
                if assessment.get("keep", True):
                    atk["_quality"] = {
                        "realism":      assessment.get("realism"),
                        "genai_novelty": assessment.get("genai_novelty"),
                        "specificity":  assessment.get("specificity"),
                        "overall":      assessment.get("overall"),
                    }
                    kept.append(atk)
                else:
                    log.info(f"  Removed {atk['id']}: {assessment.get('rejection_reason','quality')}")
                    removed += 1
        except Exception as exc:
            log.warning(f"  Critique batch {i//batch_size+1} failed: {exc} - keeping all")
            kept.extend(batch)

        time.sleep(1.5)

    log.info(f"Critique: kept {len(kept)}, removed {removed}")
    return kept


# -- Checkpoint helpers ----------------------------------------------------------

def save_checkpoint(data: dict) -> None:
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_checkpoint() -> dict:
    if CHECKPOINT.exists():
        with open(CHECKPOINT, "r", encoding="utf-8") as f:
            data = json.load(f)
        log.info(f"Resumed checkpoint: {len(data.get('attacks', []))} attacks so far")
        return data
    return None


# -- Save final taxonomy ---------------------------------------------------------

def save_taxonomy(attacks: list, categories: list) -> None:
    # Strip internal metadata
    clean = [{k: v for k, v in a.items() if not k.startswith("_")} for a in attacks]

    # Re-number sequentially
    for idx, atk in enumerate(clean, start=1):
        atk["id"] = f"ATK-{idx:03d}"

    difficulty_dist = {}
    for a in clean:
        d = a.get("detection_difficulty", "Unknown")
        difficulty_dist[d] = difficulty_dist.get(d, 0) + 1

    channels_all = sorted({ch for a in clean for ch in a.get("channels", [])})

    output = {
        "metadata": {
            "version":               "1.0.0",
            "generated_at":          time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_used":            os.getenv("GEMINI_MODEL", "models/gemini-3.6-flash"),
            "total_attacks":         len(clean),
            "categories":            [c["name"] for c in categories],
            "channels_covered":      channels_all,
            "difficulty_distribution": difficulty_dist,
        },
        "attacks": clean,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    log.info(f"\nTaxonomy saved -> {OUTPUT_PATH}")
    log.info(f"Total: {len(clean)} attacks | Channels: {len(channels_all)}")


# -- Summary ---------------------------------------------------------------------

def print_summary(taxonomy_path: Path) -> None:
    with open(taxonomy_path, "r") as f:
        data = json.load(f)

    meta    = data.get("metadata", {})
    attacks = data.get("attacks", [])

    print("\n" + "=" * 65)
    print("  TAXONOMY GENERATION COMPLETE")
    print("=" * 65)
    print(f"  Total attack vectors : {meta.get('total_attacks', len(attacks))}")
    print(f"  Model used           : {meta.get('model_used')}")
    print(f"  Generated at         : {meta.get('generated_at')}")
    print(f"  Channels covered     : {len(meta.get('channels_covered', []))}")
    print(f"  Output               : {taxonomy_path}\n")

    print("  Difficulty distribution:")
    for level, count in meta.get("difficulty_distribution", {}).items():
        bar = "#" * count
        print(f"    {level:<12} {bar} ({count})")

    print("\n  Categories & attacks:")
    cat_map = {}
    for a in attacks:
        cat_map.setdefault(a["category"], []).append(a)
    for cat, items in sorted(cat_map.items()):
        print(f"    [{len(items):2d}] {cat}")

    print("=" * 65)


# -- Main ------------------------------------------------------------------------

def generate_taxonomy(target_count: int = 40, run_critique: bool = True, resume: bool = True) -> list:
    """
    Full taxonomy generation pipeline.
    All content is 100% generated by Gemini - zero hardcoded attacks.
    """
    log.info("=" * 60)
    log.info("  GenAI Fraud Shield - Taxonomy Generator")
    log.info(f"  Target: {target_count} attacks | Model: {os.getenv('GEMINI_MODEL')}")
    log.info("=" * 60)

    llm = get_llm()

    # Resume from checkpoint if available
    checkpoint   = load_checkpoint() if resume else None
    all_attacks  = []
    categories   = []
    done_cats    = set()
    existing_ids = set()

    if checkpoint:
        all_attacks  = checkpoint.get("attacks", [])
        categories   = checkpoint.get("categories", [])
        done_cats    = set(checkpoint.get("completed_categories", []))
        existing_ids = {a["id"] for a in all_attacks}

    # Step 1: Discover categories
    if not categories:
        categories = discover_categories(llm, target_count)
        save_checkpoint({
            "attacks": all_attacks,
            "categories": categories,
            "completed_categories": list(done_cats),
        })
        time.sleep(2.0)

    # Step 2: Generate per category
    current_id = len(all_attacks) + 1
    for cat in categories:
        if cat["name"] in done_cats:
            log.info(f"Skipping '{cat['name']}' (already done)")
            continue

        batch = generate_for_category(
            llm=llm,
            category=cat,
            existing_ids=existing_ids,
            start_id=current_id,
        )
        all_attacks.extend(batch)
        current_id += len(batch)
        done_cats.add(cat["name"])

        save_checkpoint({
            "attacks": all_attacks,
            "categories": categories,
            "completed_categories": list(done_cats),
        })
        time.sleep(3.0)

    log.info(f"\nGeneration phase complete: {len(all_attacks)} attacks")

    # Step 3: Self-critique
    if run_critique and all_attacks:
        all_attacks = critique_attacks(llm, all_attacks)

    # Step 4: Save
    save_taxonomy(all_attacks, categories)

    # Cleanup checkpoint
    if CHECKPOINT.exists():
        CHECKPOINT.unlink()

    return all_attacks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate GenAI fraud attack taxonomy using Gemini",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--count",      type=int,  default=int(os.getenv("TAXONOMY_TARGET_COUNT", "40")))
    parser.add_argument("--no-critique",action="store_true")
    parser.add_argument("--no-resume",  action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    attacks = generate_taxonomy(
        target_count=args.count,
        run_critique=not args.no_critique,
        resume=not args.no_resume,
    )
    print_summary(OUTPUT_PATH)
