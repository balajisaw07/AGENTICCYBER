"""
loop/loop_orchestrator.py

Adversarial feedback loop orchestrator -- the core differentiator.

Each round:
  1. Generate attack batch (including mutated attacks from previous round)
  2. Train/retrain XGBoost classifier
  3. Identify false negatives (attacks that evaded detection)
  4. Feed false negatives to Gemini mutator
  5. Generate harder attack variants
  6. Log PR-AUC, F1, FPR per round -> loop_results.csv

The loop chart showing F1 and PR-AUC improving round-over-round
is the headline result for judges.

Usage:
    python loop/loop_orchestrator.py --rounds 3
    python loop/loop_orchestrator.py --rounds 1 --start-round 2
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from utils.llm_client import get_llm
from generate.base_loader import load_base_dataset
from generate.attack_injector import AttackInjector
from generate.synthetic_dataset import compute_velocity_features, compute_amount_features
from defend.feature_engineering import load_and_split, prepare_features, FraudFeatureEngineer
from defend.train_classifier import train_xgboost, train_isolation_forest, save_models
from defend.evaluate import evaluate_model, save_evaluation_report, get_false_negatives

log = logging.getLogger("loop_orchestrator")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

TAXONOMY_PATH    = PROJECT_ROOT / "identify" / "taxonomy.json"
SYNTHETIC_DIR    = PROJECT_ROOT / "data" / "synthetic"
MUTATED_DIR      = PROJECT_ROOT / "loop" / "mutated_attacks"
LOOP_RESULTS_CSV = PROJECT_ROOT / "data" / "results" / "loop_results.csv"
LOOP_STATE_FILE  = PROJECT_ROOT / "loop" / ".loop_state.json"

# -- Attack mutator (Gemini) ---------------------------------------------------

MUTATOR_PROMPT = """
You are an adversarial AI red-team researcher analyzing why certain payment fraud
attacks evaded a machine learning fraud detector. Your goal is to generate HARDER
attack variants that will be even more difficult to detect.

This is for DEFENSIVE research -- understanding attack mutations helps build more 
robust detectors.

CONTEXT:
- Round: {round_num}
- Classifier: XGBoost trained on {n_training_samples} samples
- These attacks achieved low fraud scores (evaded detection)

EVADED ATTACKS (with average feature values that allowed evasion):
{evaded_attacks_json}

KEY DETECTOR THRESHOLDS (features that trigger high fraud scores):
- velocity_1h > 5: High alert
- amount_zscore > 3: High alert  
- new_beneficiary = True: Elevated risk
- hour_of_day in [22-6]: Elevated risk
- sender_age_days < 30: Elevated risk
- high_entropy_device: Elevated risk

ANALYSIS TASK:
For each evaded attack:
1. Identify WHY the current injection_params produced low fraud scores
2. Generate {n_mutations} HARDER variants that preserve evasion while being more damaging
3. Adjust injection_params to stay below detector thresholds while maximizing fraud value

Return ONLY this JSON:
{{
  "analysis": "Overall pattern of why these attacks evaded (2-3 sentences)",
  "mutations": [
    {{
      "source_attack_id": "ATK-XXX",
      "mutation_id": "ATK-XXX-MUT-R{round_num}-001",
      "mutation_name": "Descriptive name for this harder variant",
      "what_changed": "Specific parameter changes and why they improve evasion",
      "evasion_strategy": "How this variant stays below detector thresholds",
      "updated_injection_params": {{
        "description": "Summary of this mutated attack's transaction pattern",
        "amount_range_min": <number>,
        "amount_range_max": <number>,
        "amount_distribution": "lognormal | uniform | bimodal",
        "velocity_per_hour_min": <int - KEEP LOW to evade velocity check>,
        "velocity_per_hour_max": <int - KEEP LOW to evade velocity check>,
        "new_beneficiary_probability": <float - KEEP LOW to evade new_beneficiary check>,
        "cross_border_probability": <float>,
        "night_transaction_probability": <float - KEEP LOW to evade night check>,
        "high_entropy_device_probability": <float - consider lowering>,
        "buildup_period_days": <int - consider longer buildup to look legitimate>,
        "channels": [<list>],
        "merchant_categories": [<list - use low-risk merchants>],
        "sender_age_days_max": <int - consider HIGHER to look like established account>,
        "round_amount_probability": <float - lower = looks less like testing>,
        "special_params": {{}}
      }}
    }}
  ]
}}
"""


def mutate_evaded_attacks(
    evaded_df: pd.DataFrame,
    round_num: int,
    taxonomy: dict,
    n_mutations_per_attack: int = 3,
    n_training_samples: int = 100000,
) -> list[dict]:
    """
    Use Gemini to analyze evaded attacks and generate harder variants.

    Args:
        evaded_df: DataFrame of attacks that evaded detection
        round_num: Current loop round
        taxonomy: Full taxonomy dict
        n_mutations_per_attack: How many variants per evaded attack type

    Returns:
        List of new attack dicts (ready to add to taxonomy for next round)
    """
    if evaded_df.empty or "attack_id" not in evaded_df.columns or evaded_df["attack_id"].dropna().empty:
        log.info("No evaded attacks with valid attack_id to mutate")
        return []

    llm = get_llm()
    attack_map = {a["id"]: a for a in taxonomy.get("attacks", [])}

    # Group evaded attacks by attack_id
    evaded_summary = []
    for attack_id, group in evaded_df.groupby("attack_id"):
        original_atk = attack_map.get(attack_id, {})
        avg_features = {
            col: float(group[col].mean())
            for col in ["classifier_score", "amount", "velocity_1h", "velocity_24h",
                        "sender_age_days", "new_beneficiary", "hour_of_day"]
            if col in group.columns
        }
        evaded_summary.append({
            "attack_id":           attack_id,
            "attack_name":         original_atk.get("name", "Unknown"),
            "category":            original_atk.get("category", "Unknown"),
            "count_evaded":        int(len(group)),
            "avg_classifier_score": round(float(group["classifier_score"].mean()), 4),
            "avg_feature_values":  {k: round(v, 4) for k, v in avg_features.items()},
            "current_injection_params": original_atk.get("injection_params", {}),
        })

    log.info(f"Mutating {len(evaded_summary)} attack types × {n_mutations_per_attack} variants")

    prompt = MUTATOR_PROMPT.format(
        round_num=round_num,
        n_training_samples=f"{n_training_samples:,}",
        evaded_attacks_json=json.dumps(evaded_summary, indent=2),
        n_mutations=n_mutations_per_attack,
    )

    try:
        result = llm.generate_json(prompt, temperature=0.75)
        analysis = result.get("analysis", "")
        mutations = result.get("mutations", [])
        log.info(f"Mutator analysis: {analysis[:150]}")
        log.info(f"Generated {len(mutations)} LLM mutations")
    except Exception as exc:
        log.warning(f"Mutation LLM call failed ({exc}) -- using heuristic attack mutator")
        mutations = []
        for summary in evaded_summary:
            aid = summary["attack_id"]
            params = dict(summary["current_injection_params"])
            # Lower velocity and amount to bypass detector rules
            params["velocity_per_hour_max"] = max(1, int(params.get("velocity_per_hour_max", 5) * 0.6))
            params["velocity_per_hour_min"] = 1
            params["amount_range_max"] = max(100, float(params.get("amount_range_max", 5000)) * 0.7)
            params["new_beneficiary_probability"] = float(params.get("new_beneficiary_probability", 0.5)) * 0.5
            params["night_transaction_probability"] = 0.1
            
            for m_idx in range(n_mutations_per_attack):
                mutations.append({
                    "source_attack_id": aid,
                    "mutation_id": f"{aid}-MUT-R{round_num}-{m_idx+1:03d}",
                    "mutation_name": f"Stealth Variant {m_idx+1} of {summary['attack_name']}",
                    "what_changed": "Reduced transaction velocity and amount range to evade threshold rules",
                    "evasion_strategy": "Operates below velocity_1h > 5 and amount_zscore > 3 trigger thresholds",
                    "updated_injection_params": params,
                })

    # Convert mutations to full attack dicts
    new_attacks = []
    for i, mut in enumerate(mutations):
        source_id = mut.get("source_attack_id", "ATK-000")
        original  = attack_map.get(source_id, {})

        new_attack = {
            **original,  # Inherit base fields
            "id":                   mut.get("mutation_id", f"{source_id}-MUT-R{round_num}-{i:03d}"),
            "name":                 mut.get("mutation_name", f"Mutated: {original.get('name','')}"),
            "injection_params":     mut.get("updated_injection_params", original.get("injection_params", {})),
            "evasion_characteristics": mut.get("evasion_strategy", original.get("evasion_characteristics", "")),
            "mutation_metadata": {
                "source_attack_id": source_id,
                "round":            round_num,
                "what_changed":     mut.get("what_changed", ""),
                "is_mutation":      True,
            },
        }
        new_attacks.append(new_attack)

    return new_attacks


# -- Loop state management ------------------------------------------------------

def save_loop_state(state: dict) -> None:
    LOOP_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOOP_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def load_loop_state() -> dict:
    if LOOP_STATE_FILE.exists():
        with open(LOOP_STATE_FILE) as f:
            return json.load(f)
    return {"completed_rounds": [], "all_round_metrics": []}


# -- Single round execution -----------------------------------------------------

def run_round(
    round_num: int,
    base_df: pd.DataFrame,
    taxonomy: dict,
    extra_attacks: list[dict],
    seed: int = 42,
    n_per_attack: int = 125,
) -> tuple[dict, pd.DataFrame]:
    """
    Execute one adversarial loop round.

    Args:
        round_num: Round number
        base_df: Base legitimate transactions
        taxonomy: Full taxonomy (with mutations from previous rounds appended)
        extra_attacks: Mutated attack dicts from previous round
        n_per_attack: Fraud samples per attack type

    Returns:
        (metrics dict, evaded_attacks DataFrame)
    """
    log.info(f"\n{'-'*55}")
    log.info(f"  ROUND {round_num} -- START")
    log.info(f"{'-'*55}")

    # -- 1. Generate attacks ----------------------------------------------------
    log.info(f"\n[{round_num}.1] Generating synthetic fraud data...")

    legit_df = base_df[base_df["is_fraud"] == 0].copy()
    if "attack_id" not in legit_df.columns:
        legit_df["attack_id"] = None
    if "attack_name" not in legit_df.columns:
        legit_df["attack_name"] = None

    # Build taxonomy for this round (original + mutations from previous rounds)
    round_taxonomy = dict(taxonomy)
    all_attacks = list(taxonomy.get("attacks", []))
    if extra_attacks:
        all_attacks = all_attacks + extra_attacks
        round_taxonomy["attacks"] = all_attacks
        log.info(f"  Total attacks this round: {len(all_attacks)} ({len(extra_attacks)} mutations added)")

    # Save temporary taxonomy for this round's injector
    round_tax_path = PROJECT_ROOT / "loop" / f"taxonomy_round_{round_num}.json"
    round_tax_path.parent.mkdir(parents=True, exist_ok=True)
    with open(round_tax_path, "w") as f:
        json.dump(round_taxonomy, f, indent=2)

    injector  = AttackInjector(base_df=legit_df, taxonomy_path=round_tax_path, seed=seed + round_num)
    fraud_df  = injector.inject_all(n_per_attack=n_per_attack)

    # Add empty narrative columns
    fraud_df["fraud_narrative_type"] = "none"
    fraud_df["fraud_narrative"]      = None

    # Combine (preserving attack metadata)
    all_cols = list(set(legit_df.columns) | set(fraud_df.columns))
    for c in all_cols:
        if c not in legit_df.columns: legit_df[c] = None
        if c not in fraud_df.columns: fraud_df[c] = None

    combined = pd.concat(
        [legit_df[all_cols], fraud_df[all_cols]],
        ignore_index=True,
    ).sample(frac=1, random_state=seed).reset_index(drop=True)

    combined = compute_velocity_features(combined)
    combined = compute_amount_features(combined)

    # Save round dataset
    round_data_path = SYNTHETIC_DIR / f"round_{round_num}_dataset.parquet"
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(round_data_path, index=False)
    log.info(f"  Round {round_num} dataset: {len(combined):,} rows -> {round_data_path}")

    # -- 2. Train classifier ----------------------------------------------------
    log.info(f"\n[{round_num}.2] Training classifier...")
    from sklearn.model_selection import train_test_split

    train_df, temp = train_test_split(combined, test_size=0.3, stratify=combined["is_fraud"], random_state=seed)
    val_df,  test_df = train_test_split(temp, test_size=0.5, stratify=temp["is_fraud"], random_state=seed)

    fe = FraudFeatureEngineer()
    X_train = fe.fit_transform(train_df);  y_train = train_df["is_fraud"].values.astype(int)
    X_val   = fe.transform(val_df);        y_val   = val_df["is_fraud"].values.astype(int)
    X_test  = fe.transform(test_df);       y_test  = test_df["is_fraud"].values.astype(int)

    xgb_model = train_xgboost(X_train, y_train, X_val, y_val, round_num)
    iso_model  = train_isolation_forest(X_train, y_train)
    save_models(xgb_model, iso_model, round_num)

    # Save feature encoder
    enc_path = PROJECT_ROOT / "defend" / "models" / f"feature_encoder_round_{round_num}.pkl"
    fe.save(enc_path)

    # -- 3. Evaluate -----------------------------------------------------------
    log.info(f"\n[{round_num}.3] Evaluating...")
    metrics = evaluate_model(
        xgb_model=xgb_model,
        iso_model=iso_model,
        X=X_test,
        y_true=y_test,
        round_num=round_num,
        split="test",
        feature_names=fe.get_feature_names(),
        val_df=test_df,
    )
    save_evaluation_report(metrics, round_num)

    # -- 4. Find false negatives ------------------------------------------------
    log.info(f"\n[{round_num}.4] Identifying evaded attacks...")
    fn_threshold = float(os.getenv("FN_THRESHOLD", "0.30"))
    evaded_df = get_false_negatives(
        xgb_model=xgb_model,
        X=X_test,
        y_true=y_test,
        fraud_df=test_df,
        threshold=fn_threshold,
    )
    metrics["false_negatives_count"] = int(len(evaded_df))

    # Save evaded attacks for inspection
    if not evaded_df.empty:
        evaded_path = MUTATED_DIR / f"evaded_round_{round_num}.parquet"
        MUTATED_DIR.mkdir(parents=True, exist_ok=True)
        evaded_df.to_parquet(evaded_path, index=False)
        log.info(f"  Evaded attacks saved -> {evaded_path}")

    return metrics, evaded_df


# -- Main loop -----------------------------------------------------------------

def run_adversarial_loop(
    n_rounds: int = 3,
    start_round: int = 0,
    n_per_attack: int = 125,
    n_mutations: int = 3,
    seed: int = 42,
) -> list[dict]:
    """
    Run the full adversarial loop for n_rounds.

    Args:
        n_rounds: Number of loop iterations
        start_round: Resume from this round (0 = start fresh)
        n_per_attack: Fraud samples per attack type per round
        n_mutations: Mutated variants per evaded attack type
        seed: Random seed

    Returns:
        List of metrics dicts, one per round
    """
    log.info("=" * 60)
    log.info("  GenAI Fraud Shield -- Adversarial Loop")
    log.info(f"  Rounds: {n_rounds} | Start: {start_round}")
    log.info("=" * 60)

    # Load taxonomy
    with open(TAXONOMY_PATH) as f:
        taxonomy = json.load(f)
    log.info(f"Taxonomy loaded: {len(taxonomy.get('attacks', []))} attacks")

    # Load base dataset once (shared across rounds)
    log.info("Loading base dataset...")
    base_df = load_base_dataset(n_rows=80_000, seed=seed)

    # Load previous state
    state = load_loop_state()
    all_metrics: list[dict] = state.get("all_round_metrics", [])
    extra_attacks: list[dict] = []

    # Load mutations from prior rounds if resuming
    if start_round > 0:
        for r in range(start_round):
            mut_path = MUTATED_DIR / f"mutations_round_{r}.json"
            if mut_path.exists():
                with open(mut_path) as f:
                    extra_attacks.extend(json.load(f))
        log.info(f"Loaded {len(extra_attacks)} mutations from previous rounds")

    for round_num in range(start_round, start_round + n_rounds):
        round_start = time.time()

        metrics, evaded_df = run_round(
            round_num=round_num,
            base_df=base_df,
            taxonomy=taxonomy,
            extra_attacks=extra_attacks,
            seed=seed,
            n_per_attack=n_per_attack,
        )
        all_metrics.append(metrics)

        # Update loop state
        state["completed_rounds"].append(round_num)
        state["all_round_metrics"] = all_metrics
        save_loop_state(state)

        round_elapsed = time.time() - round_start
        log.info(f"\nRound {round_num} complete in {round_elapsed/60:.1f} min")
        log.info(f"  PR-AUC: {metrics['pr_auc']:.4f} | F1: {metrics['f1']:.4f} | FPR: {metrics['fpr']:.4f}")
        log.info(f"  False negatives: {metrics['false_negatives_count']}")

        # -- Mutate for next round (unless this is the last round) -------------
        if round_num < start_round + n_rounds - 1:
            log.info(f"\n[{round_num}.5] Mutating evaded attacks for Round {round_num+1}...")
            if not evaded_df.empty:
                new_mutations = mutate_evaded_attacks(
                    evaded_df=evaded_df,
                    round_num=round_num,
                    taxonomy=taxonomy,
                    n_mutations_per_attack=n_mutations,
                    n_training_samples=int(len(base_df)),
                )
                extra_attacks.extend(new_mutations)

                # Save mutations to disk
                mut_path = MUTATED_DIR / f"mutations_round_{round_num}.json"
                MUTATED_DIR.mkdir(parents=True, exist_ok=True)
                with open(mut_path, "w") as f:
                    json.dump(new_mutations, f, indent=2)
                log.info(f"  {len(new_mutations)} mutations saved -> {mut_path}")
            else:
                log.info("  No evaded attacks to mutate -- detector is very strong!")

        time.sleep(2.0)  # Brief pause between rounds

    _print_loop_summary(all_metrics)
    return all_metrics


def _print_loop_summary(all_metrics: list[dict]) -> None:
    print("\n" + "=" * 65)
    print("  ADVERSARIAL LOOP COMPLETE -- SUMMARY")
    print("=" * 65)
    print(f"  {'Round':<8} {'PR-AUC':>8} {'F1':>8} {'FPR':>8} {'FN Count':>10} {'Δ PR-AUC':>10}")
    print(f"  {'-'*60}")

    prev_pr = None
    for m in all_metrics:
        delta = ""
        if prev_pr is not None:
            diff = m["pr_auc"] - prev_pr
            delta = f"{diff:+.4f}"
        print(
            f"  Round {m['round']:<3} "
            f"{m['pr_auc']:>8.4f} "
            f"{m['f1']:>8.4f} "
            f"{m['fpr']:>8.4f} "
            f"{m.get('false_negatives_count',0):>10} "
            f"{delta:>10}"
        )
        prev_pr = m["pr_auc"]

    if len(all_metrics) >= 2:
        improvement = all_metrics[-1]["pr_auc"] - all_metrics[0]["pr_auc"]
        fpr_reduction = all_metrics[0]["fpr"] - all_metrics[-1]["fpr"]
        print(f"  {'-'*60}")
        print(f"  PR-AUC improvement: {improvement:+.4f} over {len(all_metrics)} rounds")
        print(f"  FPR reduction     : {fpr_reduction:+.4f}")
    print("=" * 65)


# -- CLI -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run adversarial feedback loop",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rounds",      type=int, default=int(os.getenv("LOOP_ROUNDS","3")))
    parser.add_argument("--start-round", type=int, default=0, help="Resume from this round")
    parser.add_argument("--n-per-attack",type=int, default=int(os.getenv("N_SAMPLES_PER_ATTACK","125")))
    parser.add_argument("--n-mutations", type=int, default=3,   help="Mutations per evaded attack")
    parser.add_argument("--seed",        type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_adversarial_loop(
        n_rounds=args.rounds,
        start_round=args.start_round,
        n_per_attack=args.n_per_attack,
        n_mutations=args.n_mutations,
        seed=args.seed,
    )
