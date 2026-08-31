"""
generate/synthetic_dataset.py

Full pipeline orchestrator for synthetic fraud data generation.

Steps:
  1. Load base dataset (PaySim or Gemini-generated fallback)
  2. Inject attack patterns from taxonomy.json
  3. Optionally generate LLM narratives for social engineering attacks
  4. Combine legitimate + fraud into final labeled dataset
  5. Validate and save to data/synthetic/

Usage:
    python generate/synthetic_dataset.py
    python generate/synthetic_dataset.py --n-base 100000 --n-per-attack 125 --with-narratives
    python generate/synthetic_dataset.py --attack-ids ATK-001,ATK-008,ATK-010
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
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from generate.base_loader import load_base_dataset, get_distribution_stats
from generate.attack_injector import AttackInjector
from generate.narrative_generator import NarrativeGenerator

log = logging.getLogger("synthetic_dataset")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

OUTPUT_DIR  = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_FILE = OUTPUT_DIR / "synthetic_dataset.parquet"
OUTPUT_CSV  = OUTPUT_DIR / "synthetic_dataset.csv"
STATS_FILE  = OUTPUT_DIR / "dataset_stats.json"


# -- Velocity feature engineering ----------------------------------------------

def compute_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute transaction velocity features per sender account.
    These are critical for fraud detection (card testing, BIN attacks).
    Done efficiently with pandas groupby + rolling windows.
    """
    log.info("Computing velocity features...")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Convert timestamps to numeric for rolling
    df["ts_unix"] = df["timestamp"].astype(np.int64) // 10**9  # seconds

    velocity_1h  = np.zeros(len(df), dtype=np.int32)
    velocity_24h = np.zeros(len(df), dtype=np.int32)

    for acc, group in df.groupby("sender_account"):
        idxs = group.index.values
        times = group["ts_unix"].values
        for j, (i, t) in enumerate(zip(idxs, times)):
            velocity_1h[i]  = int(np.sum((times[:j+1] >= t - 3600) & (times[:j+1] <= t)))
            velocity_24h[i] = int(np.sum((times[:j+1] >= t - 86400) & (times[:j+1] <= t)))

    df["velocity_1h"]  = velocity_1h
    df["velocity_24h"] = velocity_24h
    df["tx_burst_ratio"] = df["velocity_1h"] / (df["velocity_24h"] + 1)
    df.drop(columns=["ts_unix"], inplace=True)

    log.info("  velocity_1h, velocity_24h, tx_burst_ratio computed")
    return df


def compute_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute amount-based statistical features per sender account.
    """
    log.info("Computing amount features...")

    # Per-account stats (fit on full data -- in production this would be historical only)
    account_stats = (
        df[df["is_fraud"] == 0]
        .groupby("sender_account")["amount"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "acc_mean_amount", "std": "acc_std_amount"})
    )
    account_stats["acc_std_amount"] = account_stats["acc_std_amount"].fillna(1.0)
    account_stats["acc_std_amount"] = account_stats["acc_std_amount"].clip(lower=1.0)

    df = df.merge(account_stats, on="sender_account", how="left")
    df["acc_mean_amount"] = df["acc_mean_amount"].fillna(df["amount"].median())
    df["acc_std_amount"]  = df["acc_std_amount"].fillna(df["amount"].std())

    # Z-score of amount relative to sender's history
    df["amount_zscore"] = (df["amount"] - df["acc_mean_amount"]) / df["acc_std_amount"]
    df["amount_zscore"] = df["amount_zscore"].clip(-10, 10)

    # Round-number flag (common in fraud)
    df["is_round_amount"] = (df["amount"] % 100 == 0).astype(int)

    # Log amount (reduces skew for tree models)
    df["log_amount"] = np.log1p(df["amount"])

    return df


# -- Statistical validation -----------------------------------------------------

def validate_dataset(
    df_base: pd.DataFrame,
    df_final: pd.DataFrame,
) -> dict:
    """
    Validate synthetic dataset quality.
    Returns a dict of pass/fail checks with details.
    """
    log.info("Validating synthetic dataset...")
    checks: dict[str, dict] = {}

    # 1. Fraud rate
    fraud_rate = df_final["is_fraud"].mean()
    checks["fraud_rate"] = {
        "value": float(fraud_rate),
        "pass": 0.005 <= fraud_rate <= 0.10,
        "note": f"{fraud_rate:.3%} fraud rate (target: 0.5% - 10%)",
    }

    # 2. Amount distribution similarity (legit rows only, KS test)
    legit_base  = df_base["amount"].dropna()
    legit_synth = df_final[df_final["is_fraud"] == 0]["amount"].dropna()
    if len(legit_synth) > 50:
        ks_stat, p_val = ks_2samp(legit_base.sample(min(5000, len(legit_base))), 
                                    legit_synth.sample(min(5000, len(legit_synth))))
        checks["amount_distribution"] = {
            "ks_stat": float(ks_stat),
            "p_value": float(p_val),
            "pass": p_val > 0.01,
            "note": "KS test on legit amount distributions",
        }

    # 3. No negative amounts
    neg_count = int((df_final["amount"] < 0).sum())
    checks["no_negative_amounts"] = {
        "value": neg_count,
        "pass": neg_count == 0,
        "note": f"{neg_count} negative amounts found",
    }

    # 4. Attack type coverage
    if "attack_id" in df_final.columns:
        n_types = df_final[df_final["is_fraud"] == 1]["attack_id"].nunique()
        checks["attack_coverage"] = {
            "value": int(n_types),
            "pass": n_types >= 5,
            "note": f"{n_types} distinct attack types in dataset",
        }

    # 5. No null transaction IDs
    null_ids = int(df_final["transaction_id"].isna().sum())
    checks["no_null_ids"] = {
        "value": null_ids,
        "pass": null_ids == 0,
        "note": f"{null_ids} null transaction IDs",
    }

    passed = sum(1 for v in checks.values() if v["pass"])
    total  = len(checks)
    log.info(f"Validation: {passed}/{total} checks passed")
    for name, result in checks.items():
        status = "OK" if result["pass"] else "✗"
        log.info(f"  {status} {name}: {result['note']}")

    return checks


# -- Dataset statistics ---------------------------------------------------------

def compute_dataset_stats(df: pd.DataFrame) -> dict:
    """Compute and return summary statistics for the final dataset."""
    fraud_df = df[df["is_fraud"] == 1]
    legit_df = df[df["is_fraud"] == 0]

    stats: dict = {
        "generated_at":        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_rows":          int(len(df)),
        "fraud_rows":          int(len(fraud_df)),
        "legitimate_rows":     int(len(legit_df)),
        "fraud_rate":          float(df["is_fraud"].mean()),
        "amount": {
            "overall_mean":    float(df["amount"].mean()),
            "fraud_mean":      float(fraud_df["amount"].mean()),
            "legit_mean":      float(legit_df["amount"].mean()),
            "overall_median":  float(df["amount"].median()),
        },
        "channels":            df["channel"].value_counts().to_dict(),
        "fraud_by_channel":    fraud_df["channel"].value_counts().to_dict() if len(fraud_df) else {},
        "date_range": {
            "min": str(df["timestamp"].min()),
            "max": str(df["timestamp"].max()),
        },
    }

    if "attack_id" in df.columns:
        stats["attack_distribution"] = (
            fraud_df.groupby(["attack_id", "attack_name"])
            .size()
            .reset_index(name="count")
            .to_dict("records")
        )

    return stats


# -- Main pipeline -------------------------------------------------------------

def build_dataset(
    n_base: int = 100_000,
    n_per_attack: int = 125,
    with_narratives: bool = False,
    narratives_per_attack: int = 20,
    attack_ids: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Full pipeline: base -> inject -> feature engineer -> validate -> save.

    Args:
        n_base: Number of base (legitimate) transactions
        n_per_attack: Synthetic fraud samples per attack type
        with_narratives: Generate LLM narratives for SE attacks
        narratives_per_attack: Max narratives per attack type
        attack_ids: Generate only these attack IDs (None = all)
        seed: Random seed

    Returns:
        Final labeled DataFrame
    """
    log.info("=" * 60)
    log.info("  GenAI Fraud Shield -- Synthetic Dataset Generator")
    log.info(f"  Base: {n_base:,} | Per attack: {n_per_attack} | Narratives: {with_narratives}")
    log.info("=" * 60)

    # -- Step 1: Load base dataset ------------------------------------------------
    log.info("\n[1/6] Loading base dataset...")
    base_df = load_base_dataset(n_rows=n_base, seed=seed)
    base_stats = get_distribution_stats(base_df)
    log.info(f"  Base rows: {len(base_df):,} | Fraud rate: {base_stats['fraud_rate']:.3%}")

    # Separate legitimate transactions (remove any existing fraud from base)
    legit_df = base_df[base_df["is_fraud"] == 0].copy()
    log.info(f"  Legitimate transactions: {len(legit_df):,}")

    # -- Step 2: Generate synthetic fraud -----------------------------------------
    log.info("\n[2/6] Injecting attack patterns...")
    injector  = AttackInjector(base_df=legit_df, seed=seed)
    fraud_df  = injector.inject_all(n_per_attack=n_per_attack, attack_ids=attack_ids)
    log.info(f"  Fraud rows: {len(fraud_df):,}")

    # -- Step 3: LLM narrative generation (optional) ------------------------------
    if with_narratives:
        log.info("\n[3/6] Generating LLM fraud narratives...")
        narrative_gen = NarrativeGenerator()
        fraud_df = narrative_gen.generate_batch(
            fraud_df,
            max_per_attack=narratives_per_attack,
        )
    else:
        log.info("\n[3/6] Skipping narrative generation (use --with-narratives to enable)")
        fraud_df["fraud_narrative_type"] = "none"
        fraud_df["fraud_narrative"] = None

    # -- Step 4: Combine and feature engineer -------------------------------------
    log.info("\n[4/6] Combining and feature engineering...")

    # Add empty attack columns to legit rows
    for col in ["attack_id", "attack_name", "attack_category", "detection_difficulty",
                "fraud_narrative_type", "fraud_narrative"]:
        if col not in legit_df.columns:
            legit_df[col] = None

    # Ensure same columns
    common_cols = list(set(legit_df.columns) & set(fraud_df.columns))
    combined = pd.concat(
        [legit_df[common_cols], fraud_df[common_cols]],
        ignore_index=True,
    )

    # Shuffle
    combined = combined.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Velocity features (on combined dataset)
    combined = compute_velocity_features(combined)

    # Amount features
    combined = compute_amount_features(combined)

    # -- Step 5: Validate ---------------------------------------------------------
    log.info("\n[5/6] Validating dataset...")
    validation = validate_dataset(legit_df, combined)
    all_passed = all(v["pass"] for v in validation.values())
    if not all_passed:
        log.warning("Some validation checks failed -- review stats before training")

    # -- Step 6: Save -------------------------------------------------------------
    log.info("\n[6/6] Saving dataset...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save as parquet (fast, typed) + CSV (human-readable)
    combined.to_parquet(OUTPUT_FILE, index=False)
    combined.to_csv(OUTPUT_CSV, index=False)

    # Save statistics
    stats = compute_dataset_stats(combined)
    stats["validation"] = validation
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2, default=str)

    log.info(f"\n  Dataset saved -> {OUTPUT_FILE}")
    log.info(f"  CSV copy -> {OUTPUT_CSV}")
    log.info(f"  Stats -> {STATS_FILE}")

    _print_summary(stats)
    return combined


def _print_summary(stats: dict) -> None:
    print("\n" + "=" * 60)
    print("  DATASET GENERATION COMPLETE")
    print("=" * 60)
    print(f"  Total rows       : {stats['total_rows']:,}")
    print(f"  Legitimate rows  : {stats['legitimate_rows']:,}")
    print(f"  Fraud rows       : {stats['fraud_rows']:,}")
    print(f"  Fraud rate       : {stats['fraud_rate']:.3%}")
    print(f"\n  Amount stats:")
    print(f"    Legit avg      : {stats['amount']['legit_mean']:>12,.2f}")
    print(f"    Fraud avg      : {stats['amount']['fraud_mean']:>12,.2f}")
    if "attack_distribution" in stats:
        print(f"\n  Attack type distribution:")
        for entry in stats["attack_distribution"][:10]:
            print(f"    {entry['attack_id']} {entry.get('attack_name','')[:35]:<35} {entry['count']:>5}")
    print("=" * 60)


# -- CLI -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build synthetic fraud dataset from taxonomy",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-base",          type=int, default=100_000, help="Base legitimate transactions")
    parser.add_argument("--n-per-attack",    type=int, default=int(os.getenv("N_SAMPLES_PER_ATTACK","125")),
                        help="Fraud samples per attack type")
    parser.add_argument("--with-narratives", action="store_true", help="Generate LLM narrative text")
    parser.add_argument("--narratives-per-attack", type=int, default=20)
    parser.add_argument("--attack-ids",      type=str, default=None,
                        help="Comma-separated attack IDs to generate (e.g. ATK-001,ATK-008)")
    parser.add_argument("--seed",            type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    attack_ids = None
    if args.attack_ids:
        attack_ids = [aid.strip() for aid in args.attack_ids.split(",")]

    build_dataset(
        n_base=args.n_base,
        n_per_attack=args.n_per_attack,
        with_narratives=args.with_narratives,
        narratives_per_attack=args.narratives_per_attack,
        attack_ids=attack_ids,
        seed=args.seed,
    )
