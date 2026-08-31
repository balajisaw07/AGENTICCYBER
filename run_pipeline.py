"""
run_pipeline.py

Master end-to-end pipeline orchestrator.
Run this file to execute the full GenAI Fraud Shield pipeline
from scratch or resume from a checkpoint.

Stages:
  1. IDENTIFY  -- Generate attack taxonomy via Gemini
  2. GENERATE  -- Build synthetic fraud dataset
  3. DEFEND    -- Train XGBoost + Isolation Forest classifier
  4. LOOP      -- Run adversarial feedback loop (N rounds)
  5. SERVE     -- Launch web dashboard

Usage:
    python run_pipeline.py                        # Full pipeline
    python run_pipeline.py --stages 1,2           # Only Identify + Generate
    python run_pipeline.py --stages 3             # Only Defend (needs dataset)
    python run_pipeline.py --stages 4             # Only Loop (needs model)
    python run_pipeline.py --stages 5             # Only launch server
    python run_pipeline.py --skip-taxonomy        # Use existing taxonomy.json
    python run_pipeline.py --loop-rounds 3        # Run 3 adversarial rounds
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

# Fix Windows console encoding
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")

# -- Paths ---------------------------------------------------------------------

TAXONOMY_PATH  = PROJECT_ROOT / "identify"  / "taxonomy.json"
DATASET_PATH   = PROJECT_ROOT / "data"      / "synthetic" / "synthetic_dataset.parquet"
MODEL_PATH     = PROJECT_ROOT / "defend"    / "models"    / "xgboost_round_0.json"
LOOP_RESULTS   = PROJECT_ROOT / "data"      / "results"   / "loop_results.csv"

# -- Stage runners -------------------------------------------------------------

def print_banner(stage_num: int, title: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  STAGE {stage_num}: {title}")
    print("=" * width)


def run_stage_1_identify(
    target_count: int = 40,
    skip_if_exists: bool = True,
    run_critique: bool = True,
) -> bool:
    """
    Stage 1: Generate the attack taxonomy using Gemini.
    All 40 attack vectors are created dynamically -- zero hardcoded content.
    """
    print_banner(1, "IDENTIFY -- Generating Attack Taxonomy")

    if skip_if_exists and TAXONOMY_PATH.exists():
        with open(TAXONOMY_PATH) as f:
            data = json.load(f)
        n = len(data.get("attacks", []))
        log.info(f"Existing taxonomy.json found with {n} attacks -- skipping generation")
        log.info("  To regenerate: delete identify/taxonomy.json and run again")
        return True

    log.info(f"Generating taxonomy with {target_count} attacks using Gemini...")
    log.info("  This will take 5-15 minutes (40 LLM calls + critique pass)")

    from identify.taxonomy_generator import generate_taxonomy
    from identify.taxonomy_critique import run_critique as critique

    t0 = time.time()
    attacks = generate_taxonomy(
        target_count=target_count,
        run_critique=run_critique,
        resume=True,
    )

    if run_critique and TAXONOMY_PATH.exists():
        log.info("Running standalone critique pass for quality improvement...")
        critique(taxonomy_path=TAXONOMY_PATH, quality_threshold=6.0)

    elapsed = time.time() - t0
    log.info(f"Stage 1 complete in {elapsed/60:.1f} min -- {len(attacks)} attacks in taxonomy")
    return True


def run_stage_2_generate(
    n_base: int = 100_000,
    n_per_attack: int = 125,
    with_narratives: bool = False,
    skip_if_exists: bool = False,
) -> bool:
    """
    Stage 2: Generate synthetic fraud dataset.
    Uses taxonomy.json injection_params to create realistic fraud transactions.
    """
    print_banner(2, "GENERATE -- Building Synthetic Dataset")

    if not TAXONOMY_PATH.exists():
        log.error("taxonomy.json not found -- run Stage 1 first")
        return False

    if skip_if_exists and DATASET_PATH.exists():
        df_size = DATASET_PATH.stat().st_size // 1024 // 1024
        log.info(f"Existing dataset found ({df_size} MB) -- skipping generation")
        return True

    log.info(f"Building dataset: {n_base:,} base + {n_per_attack} samples/attack")
    log.info(f"  Narratives: {'enabled' if with_narratives else 'disabled'}")

    from generate.synthetic_dataset import build_dataset
    t0 = time.time()
    df = build_dataset(
        n_base=n_base,
        n_per_attack=n_per_attack,
        with_narratives=with_narratives,
    )
    elapsed = time.time() - t0
    log.info(f"Stage 2 complete in {elapsed:.0f}s -- {len(df):,} rows, fraud_rate={df['is_fraud'].mean():.3%}")
    return True


def run_stage_3_defend(round_num: int = 0) -> bool:
    """
    Stage 3: Train XGBoost + Isolation Forest classifier.
    Computes PR-AUC, F1, confusion matrix, per-attack breakdown.
    """
    print_banner(3, "DEFEND -- Training Classifier")

    if not DATASET_PATH.exists():
        log.error("Dataset not found -- run Stage 2 first")
        return False

    log.info(f"Training classifier (Round {round_num})...")
    log.info("  Expected: 30-120 seconds depending on dataset size")

    from defend.train_classifier import run_training
    t0 = time.time()
    metrics = run_training(data_path=DATASET_PATH, round_num=round_num)
    elapsed = time.time() - t0

    log.info(f"Stage 3 complete in {elapsed:.0f}s")
    log.info(f"  PR-AUC : {metrics['pr_auc']:.4f}")
    log.info(f"  F1     : {metrics['f1']:.4f}")
    log.info(f"  FPR    : {metrics['fpr']:.4f}")
    return True


def run_stage_4_loop(
    n_rounds: int = 3,
    n_per_attack: int = 125,
    start_round: int = 1,
) -> bool:
    """
    Stage 4: Run adversarial feedback loop.
    Each round: generate attacks -> train -> find false negatives -> Gemini mutates -> harder attacks.
    This is the core differentiator -- PR-AUC should improve round over round.
    """
    print_banner(4, f"LOOP -- Adversarial Feedback Loop ({n_rounds} rounds)")

    if not TAXONOMY_PATH.exists():
        log.error("taxonomy.json not found -- run Stage 1 first")
        return False

    log.info(f"Running {n_rounds} adversarial rounds starting from Round {start_round}")
    log.info("  Each round: generate -> train -> evaluate -> mutate -> repeat")
    log.info(f"  Expected: {n_rounds * 5}-{n_rounds * 15} min total")

    from loop.loop_orchestrator import run_adversarial_loop
    t0 = time.time()
    all_metrics = run_adversarial_loop(
        n_rounds=n_rounds,
        start_round=start_round,
        n_per_attack=n_per_attack,
    )
    elapsed = time.time() - t0

    log.info(f"Stage 4 complete in {elapsed/60:.1f} min")
    if len(all_metrics) >= 2:
        improvement = all_metrics[-1]["pr_auc"] - all_metrics[0]["pr_auc"]
        log.info(f"  PR-AUC improvement: {improvement:+.4f} over {len(all_metrics)} rounds")
    return True


def run_stage_5_serve(port: int = 8000) -> bool:
    """
    Stage 5: Launch the FastAPI backend + open the web dashboard.
    """
    print_banner(5, "SERVE -- Launching Web Dashboard")

    frontend_path = PROJECT_ROOT / "webapp" / "frontend" / "index.html"

    log.info(f"Starting FastAPI server on port {port}...")
    log.info(f"  API docs   : http://localhost:{port}/docs")
    log.info(f"  Dashboard  : {frontend_path}")
    log.info("")
    log.info("  Open the dashboard in your browser:")
    log.info(f"  -> {frontend_path.as_uri()}")
    log.info("")
    log.info("  Press Ctrl+C to stop the server")

    try:
        subprocess.run(
            [
                sys.executable, "-m", "uvicorn",
                "webapp.backend.main:app",
                "--reload",
                f"--port={port}",
                "--host=0.0.0.0",
            ],
            cwd=str(PROJECT_ROOT),
        )
    except KeyboardInterrupt:
        log.info("Server stopped")
    return True


# -- Status checker -------------------------------------------------------------

def print_status() -> None:
    """Print current pipeline status -- which stages are ready."""
    print("\n" + "-" * 55)
    print("  PIPELINE STATUS")
    print("-" * 55)

    checks = [
        ("Taxonomy (Stage 1)",   TAXONOMY_PATH.exists()),
        ("Dataset (Stage 2)",    DATASET_PATH.exists()),
        ("Model (Stage 3)",      MODEL_PATH.exists()),
        ("Loop results (Stage 4)", LOOP_RESULTS.exists()),
    ]

    for label, ready in checks:
        status = "[OK]" if ready else "[ ] Not yet"
        print(f"  {status}  {label}")

    if TAXONOMY_PATH.exists():
        with open(TAXONOMY_PATH) as f:
            tax = json.load(f)
        print(f"\n  Taxonomy: {len(tax.get('attacks', []))} attacks")

    if DATASET_PATH.exists():
        size_mb = DATASET_PATH.stat().st_size // 1024 // 1024
        print(f"  Dataset:  {size_mb} MB parquet")

    if LOOP_RESULTS.exists():
        import pandas as pd
        df = pd.read_csv(LOOP_RESULTS)
        test_rounds = df[df.get("split", pd.Series(["test"] * len(df))) == "test"]
        if len(test_rounds):
            best = test_rounds.loc[test_rounds["pr_auc"].idxmax()]
            print(f"  Best PR-AUC: {best['pr_auc']:.4f} (Round {int(best['round'])})")

    print("-" * 55)


# -- CLI -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GenAI Fraud Shield -- Full Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py                       Full pipeline (all stages)
  python run_pipeline.py --stages 1,2,3        Identify + Generate + Train
  python run_pipeline.py --stages 4 --rounds 3 Run 3 loop rounds
  python run_pipeline.py --stages 5            Launch dashboard only
  python run_pipeline.py --status              Show current pipeline status
        """,
    )
    parser.add_argument(
        "--stages", type=str, default="1,2,3,4,5",
        help="Comma-separated stage numbers to run (1=Identify, 2=Generate, 3=Defend, 4=Loop, 5=Serve)",
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Show pipeline status and exit",
    )
    parser.add_argument(
        "--taxonomy-count", type=int,
        default=int(os.getenv("TAXONOMY_TARGET_COUNT", "40")),
        help="Target number of attack vectors (Stage 1)",
    )
    parser.add_argument(
        "--n-base", type=int, default=100_000,
        help="Legitimate transaction count (Stage 2)",
    )
    parser.add_argument(
        "--n-per-attack", type=int,
        default=int(os.getenv("N_SAMPLES_PER_ATTACK", "125")),
        help="Synthetic fraud samples per attack type (Stages 2+4)",
    )
    parser.add_argument(
        "--with-narratives", action="store_true",
        help="Generate LLM fraud narratives (Stage 2 -- slower, richer dataset)",
    )
    parser.add_argument(
        "--loop-rounds", type=int,
        default=int(os.getenv("LOOP_ROUNDS", "3")),
        help="Number of adversarial loop rounds (Stage 4)",
    )
    parser.add_argument(
        "--port", type=int,
        default=int(os.getenv("API_PORT", "8000")),
        help="API server port (Stage 5)",
    )
    parser.add_argument(
        "--skip-taxonomy", action="store_true",
        help="Skip taxonomy generation if taxonomy.json already exists",
    )
    parser.add_argument(
        "--no-critique", action="store_true",
        help="Skip LLM critique pass on taxonomy (Stage 1)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Always print status first
    print_status()

    if args.status:
        return

    # Parse stages
    try:
        stages = [int(s.strip()) for s in args.stages.split(",")]
    except ValueError:
        print(f"Invalid --stages: {args.stages}")
        sys.exit(1)

    print(f"\nRunning stages: {stages}")
    print(f"  Gemini model : {os.getenv('GEMINI_MODEL', 'gemini-1.5-pro')}")
    print()

    success_all = True
    t_start = time.time()

    for stage in stages:
        ok = True
        if stage == 1:
            ok = run_stage_1_identify(
                target_count=args.taxonomy_count,
                skip_if_exists=args.skip_taxonomy,
                run_critique=not args.no_critique,
            )
        elif stage == 2:
            ok = run_stage_2_generate(
                n_base=args.n_base,
                n_per_attack=args.n_per_attack,
                with_narratives=args.with_narratives,
            )
        elif stage == 3:
            ok = run_stage_3_defend(round_num=0)
        elif stage == 4:
            # Start loop from round 1 (round 0 is the baseline from Stage 3)
            ok = run_stage_4_loop(
                n_rounds=args.loop_rounds,
                n_per_attack=args.n_per_attack,
                start_round=1,
            )
        elif stage == 5:
            ok = run_stage_5_serve(port=args.port)
        else:
            log.warning(f"Unknown stage: {stage} -- skipping")

        if not ok:
            log.error(f"Stage {stage} failed -- stopping pipeline")
            success_all = False
            break

    total_elapsed = time.time() - t_start

    print("\n" + "=" * 55)
    if success_all:
        print(f"  [DONE] PIPELINE COMPLETE in {total_elapsed/60:.1f} min")
    else:
        print(f"  [FAIL] PIPELINE INCOMPLETE - check errors above")
    print("=" * 55)

    print_status()


if __name__ == "__main__":
    main()
