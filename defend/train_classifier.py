"""
defend/train_classifier.py

Trains the XGBoost fraud classifier + Isolation Forest anomaly detector.
Designed to be called once per adversarial loop round.

Key design decisions:
- PR-AUC as primary metric (not ROC-AUC) -- correct for imbalanced fraud data
- scale_pos_weight computed from actual data to handle class imbalance
- Early stopping to prevent overfitting
- Saves model artifact + metrics per loop round

Usage:
    python defend/train_classifier.py
    python defend/train_classifier.py --round 1 --data data/synthetic/synthetic_dataset.parquet
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.ensemble import IsolationForest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from defend.feature_engineering import load_and_split, prepare_features, SYNTHETIC_PATH
from defend.evaluate import evaluate_model, save_evaluation_report

log = logging.getLogger("train_classifier")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

MODELS_DIR   = PROJECT_ROOT / "defend" / "models"
RESULTS_DIR  = PROJECT_ROOT / "data" / "results"

# -- XGBoost hyperparameters ---------------------------------------------------

XGBOOST_PARAMS = {
    "n_estimators":       500,
    "max_depth":          6,
    "min_child_weight":   5,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "reg_alpha":          0.1,      # L1
    "reg_lambda":         1.0,      # L2
    "learning_rate":      0.05,
    "early_stopping_rounds": 50,
    "eval_metric":        ["aucpr", "logloss"],
    "random_state":       42,
    "n_jobs":             -1,
    "verbosity":          0,
    "tree_method":        "hist",   # Faster on CPU
}


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    round_num: int = 0,
) -> xgb.XGBClassifier:
    """
    Train XGBoost classifier with automatic class-imbalance handling.

    Args:
        round_num: Adversarial loop round number (0 = baseline)

    Returns:
        Fitted XGBClassifier
    """
    # Compute scale_pos_weight dynamically from actual data
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    log.info(f"Training XGBoost (Round {round_num})")
    log.info(f"  Train: {len(y_train):,} rows | Fraud: {n_pos:,} ({n_pos/len(y_train):.2%})")
    log.info(f"  scale_pos_weight: {scale_pos_weight:.1f}")

    params = {**XGBOOST_PARAMS, "scale_pos_weight": scale_pos_weight}

    model = xgb.XGBClassifier(**params)

    t0 = time.time()
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    elapsed = time.time() - t0

    best_iter = model.best_iteration
    log.info(f"  Training complete in {elapsed:.1f}s | Best iteration: {best_iter}")

    return model


def train_isolation_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> IsolationForest:
    """
    Train Isolation Forest on LEGITIMATE transactions only.
    Detects novel attacks that fall outside the learned normal distribution.
    """
    log.info("Training Isolation Forest (on legit transactions only)...")

    legit_X = X_train[y_train == 0]
    contamination = float(np.clip(
        (y_train == 1).mean(),  # Use actual fraud rate
        0.001, 0.1
    ))

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(legit_X)
    log.info(f"  IsolationForest trained on {len(legit_X):,} legitimate samples")
    log.info(f"  Contamination estimate: {contamination:.4f}")
    return iso


# -- Save / load helpers -------------------------------------------------------

def save_models(
    xgb_model:  xgb.XGBClassifier,
    iso_model:  IsolationForest,
    round_num:  int,
) -> dict[str, Path]:
    """Save all model artifacts for a given loop round."""
    import pickle

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    xgb_path = MODELS_DIR / f"xgboost_round_{round_num}.json"
    iso_path  = MODELS_DIR / f"isolation_forest_round_{round_num}.pkl"
    enc_path  = MODELS_DIR / f"feature_encoder_round_{round_num}.pkl"

    xgb_model.save_model(str(xgb_path))
    with open(iso_path, "wb") as f:
        pickle.dump(iso_model, f)

    log.info(f"Models saved -> {MODELS_DIR}/")
    return {"xgboost": xgb_path, "isolation_forest": iso_path}


def load_model(round_num: int) -> tuple[xgb.XGBClassifier, IsolationForest]:
    """Load XGBoost + IsolationForest for a given round."""
    import pickle

    xgb_path = MODELS_DIR / f"xgboost_round_{round_num}.json"
    iso_path  = MODELS_DIR / f"isolation_forest_round_{round_num}.pkl"

    if not xgb_path.exists():
        raise FileNotFoundError(f"No model for round {round_num}: {xgb_path}")

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(xgb_path))

    with open(iso_path, "rb") as f:
        iso_model = pickle.load(f)

    return xgb_model, iso_model


# -- Full training pipeline ----------------------------------------------------

def run_training(
    data_path: Path = SYNTHETIC_PATH,
    round_num: int = 0,
    seed: int = 42,
) -> dict:
    """
    Full training pipeline for one loop round.

    Args:
        data_path: Path to synthetic dataset parquet
        round_num: Adversarial loop round (0 = baseline)
        seed: Random seed

    Returns:
        Evaluation metrics dict
    """
    log.info("=" * 60)
    log.info(f"  Training -- Round {round_num}")
    log.info("=" * 60)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Run: python generate/synthetic_dataset.py"
        )

    # -- Load and split ---------------------------------------------------------
    train_df, val_df, test_df = load_and_split(data_path=data_path, seed=seed)

    enc_path = MODELS_DIR / f"feature_encoder_round_{round_num}.pkl"
    X_train, y_train, X_val, y_val, X_test, y_test, fe = prepare_features(
        train_df, val_df, test_df,
        save_encoder_path=enc_path,
    )

    # -- Train XGBoost ----------------------------------------------------------
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val, round_num)

    # -- Train Isolation Forest -------------------------------------------------
    iso_model = train_isolation_forest(X_train, y_train)

    # -- Evaluate on validation set ---------------------------------------------
    log.info("\nEvaluating on validation set...")
    val_metrics = evaluate_model(
        xgb_model=xgb_model,
        iso_model=iso_model,
        X=X_val,
        y_true=y_val,
        round_num=round_num,
        split="val",
        feature_names=fe.get_feature_names(),
        val_df=val_df,
    )

    # -- Evaluate on test set ---------------------------------------------------
    log.info("Evaluating on test set (final holdout)...")
    test_metrics = evaluate_model(
        xgb_model=xgb_model,
        iso_model=iso_model,
        X=X_test,
        y_true=y_test,
        round_num=round_num,
        split="test",
        feature_names=fe.get_feature_names(),
        val_df=test_df,
    )

    # -- Save models ------------------------------------------------------------
    save_models(xgb_model, iso_model, round_num)

    # -- Save full report -------------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "round": round_num,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": str(data_path),
        "train_size": int(len(y_train)),
        "val_size":   int(len(y_val)),
        "test_size":  int(len(y_test)),
        "val_metrics":  val_metrics,
        "test_metrics": test_metrics,
        "xgboost_params": {k: v for k, v in XGBOOST_PARAMS.items()
                           if k not in ["eval_metric"]},
    }

    report_path = RESULTS_DIR / f"training_report_round_{round_num}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    save_evaluation_report(test_metrics, round_num)

    _print_metrics_table(val_metrics, test_metrics, round_num)
    return test_metrics


def _print_metrics_table(val: dict, test: dict, round_num: int) -> None:
    print(f"\n{'='*55}")
    print(f"  ROUND {round_num} RESULTS")
    print(f"{'='*55}")
    print(f"  {'Metric':<20} {'Val':>10} {'Test':>10}")
    print(f"  {'-'*40}")
    metrics = ["pr_auc", "f1", "precision", "recall", "fpr", "roc_auc"]
    labels  = ["PR-AUC", "F1-Score", "Precision", "Recall", "FPR (False +ve)", "ROC-AUC"]
    for metric, label in zip(metrics, labels):
        v = val.get(metric, 0)
        t = test.get(metric, 0)
        marker = " ◄" if metric == "pr_auc" else ""
        print(f"  {label:<20} {v:>10.4f} {t:>10.4f}{marker}")
    print(f"  {'True Positives':<20} {val.get('true_positives',0):>10} {test.get('true_positives',0):>10}")
    print(f"  {'False Negatives':<20} {val.get('false_negatives',0):>10} {test.get('false_negatives',0):>10}")
    print(f"  {'False Positives':<20} {val.get('false_positives',0):>10} {test.get('false_positives',0):>10}")
    print(f"{'='*55}")
    print(f"  ◄ Primary metric (PR-AUC is correct for imbalanced fraud)")


# -- CLI -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train fraud classifier for one loop round",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--round", type=int, default=0, help="Adversarial loop round number")
    parser.add_argument("--data",  type=Path, default=SYNTHETIC_PATH, help="Dataset path")
    parser.add_argument("--seed",  type=int,  default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(data_path=args.data, round_num=args.round, seed=args.seed)
