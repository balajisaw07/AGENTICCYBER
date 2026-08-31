"""
defend/evaluate.py

Evaluation module -- computes full metrics suite for the fraud classifier.
All metrics are computed here so they're consistent across training,
loop rounds, and the web dashboard.

Primary metric: PR-AUC (not ROC-AUC -- see note below)
Secondary:      F1, Precision, Recall, FPR, Confusion Matrix, ROC-AUC

Note on PR-AUC vs ROC-AUC:
  Fraud datasets are heavily imbalanced (0.1-3% fraud rate).
  ROC-AUC is misleadingly high because it includes true negatives
  (which dominate). PR-AUC focuses on the fraud minority class,
  which is what actually matters operationally.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

log = logging.getLogger("evaluate")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

RESULTS_DIR = PROJECT_ROOT / "data" / "results"


# -- Core evaluation -----------------------------------------------------------

def evaluate_model(
    xgb_model,
    iso_model,
    X: np.ndarray,
    y_true: np.ndarray,
    round_num: int = 0,
    split: str = "val",
    threshold: float = 0.5,
    feature_names: list[str] | None = None,
    val_df: pd.DataFrame | None = None,
) -> dict:
    """
    Evaluate XGBoost + IsolationForest ensemble on a dataset split.

    Returns:
        Comprehensive metrics dict for this split and round.
    """
    # -- XGBoost probabilities --------------------------------------------------
    y_proba_xgb = xgb_model.predict_proba(X)[:, 1]

    # -- IsolationForest anomaly scores -----------------------------------------
    iso_scores   = iso_model.score_samples(X)  # Lower = more anomalous
    iso_anomaly  = (iso_scores < iso_model.offset_).astype(int)

    # -- Ensemble prediction ----------------------------------------------------
    # Strategy: flag if XGBoost score ≥ threshold OR IsoForest flags as anomaly
    y_pred_xgb      = (y_proba_xgb >= threshold).astype(int)
    y_pred_ensemble = np.maximum(y_pred_xgb, iso_anomaly)

    # -- Primary metrics (XGBoost alone -- the main classifier) -----------------
    pr_auc    = float(average_precision_score(y_true, y_proba_xgb))
    roc_auc   = float(roc_auc_score(y_true, y_proba_xgb))
    f1        = float(f1_score(y_true, y_pred_xgb, zero_division=0))
    precision = float(precision_score(y_true, y_pred_xgb, zero_division=0))
    recall    = float(recall_score(y_true, y_pred_xgb, zero_division=0))

    # -- Confusion matrix -------------------------------------------------------
    cm = confusion_matrix(y_true, y_pred_xgb)
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / max(fp + tn, 1))  # False positive rate

    # -- Ensemble metrics -------------------------------------------------------
    f1_ens        = float(f1_score(y_true, y_pred_ensemble, zero_division=0))
    precision_ens = float(precision_score(y_true, y_pred_ensemble, zero_division=0))
    recall_ens    = float(recall_score(y_true, y_pred_ensemble, zero_division=0))
    cm_ens = confusion_matrix(y_true, y_pred_ensemble)
    tn_e, fp_e, fn_e, tp_e = cm_ens.ravel()
    fpr_ens = float(fp_e / max(fp_e + tn_e, 1))

    # -- PR curve points (for web dashboard chart) ------------------------------
    prec_curve, rec_curve, pr_thresholds = precision_recall_curve(y_true, y_proba_xgb)
    roc_fpr, roc_tpr, _ = roc_curve(y_true, y_proba_xgb)

    # Downsample curve for JSON storage
    step = max(1, len(prec_curve) // 100)
    pr_curve_data = {
        "precision": prec_curve[::step].tolist(),
        "recall":    rec_curve[::step].tolist(),
    }
    roc_curve_data = {
        "fpr": roc_fpr[::step].tolist(),
        "tpr": roc_tpr[::step].tolist(),
    }

    # -- Per-attack-type breakdown (if attack_id available) --------------------
    attack_breakdown: list[dict] = []
    if val_df is not None and "attack_id" in val_df.columns:
        fraud_mask = y_true == 1
        df_fraud   = val_df[fraud_mask].copy()
        proba_fraud = y_proba_xgb[fraud_mask]
        pred_fraud  = y_pred_xgb[fraud_mask]

        for attack_id, grp in df_fraud.groupby("attack_id"):
            idx  = grp.index - grp.index.min()
            gp   = proba_fraud[df_fraud["attack_id"].values == attack_id]
            gd   = pred_fraud[df_fraud["attack_id"].values == attack_id]
            attack_breakdown.append({
                "attack_id":        str(attack_id),
                "attack_name":      str(grp["attack_name"].iloc[0]) if "attack_name" in grp.columns else "",
                "total_samples":    int(len(grp)),
                "detected":         int(gd.sum()),
                "missed":           int(len(gd) - gd.sum()),
                "detection_rate":   float(gd.mean()),
                "avg_fraud_score":  float(gp.mean()),
            })
        attack_breakdown.sort(key=lambda x: x["detection_rate"])

    # -- Feature importance (top 10) --------------------------------------------
    feature_importance: list[dict] = []
    if feature_names and hasattr(xgb_model, "feature_importances_"):
        importances = xgb_model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:10]
        feature_importance = [
            {"feature": feature_names[i], "importance": float(importances[i])}
            for i in top_idx
        ]

    metrics = {
        "round":          round_num,
        "split":          split,
        "threshold":      threshold,
        "n_samples":      int(len(y_true)),
        "n_fraud":        int(y_true.sum()),
        "fraud_rate":     float(y_true.mean()),

        # Primary metrics (XGBoost)
        "pr_auc":         round(pr_auc, 6),
        "roc_auc":        round(roc_auc, 6),
        "f1":             round(f1, 6),
        "precision":      round(precision, 6),
        "recall":         round(recall, 6),
        "fpr":            round(fpr, 6),

        # Confusion matrix
        "true_positives":  int(tp),
        "false_positives": int(fp),
        "true_negatives":  int(tn),
        "false_negatives": int(fn),

        # Ensemble metrics
        "ensemble": {
            "f1":        round(f1_ens, 6),
            "precision": round(precision_ens, 6),
            "recall":    round(recall_ens, 6),
            "fpr":       round(fpr_ens, 6),
            "true_positives":  int(tp_e),
            "false_negatives": int(fn_e),
            "false_positives": int(fp_e),
        },

        # Curve data for dashboard
        "pr_curve":  pr_curve_data,
        "roc_curve": roc_curve_data,

        # Per-attack breakdown
        "attack_breakdown":   attack_breakdown,
        "feature_importance": feature_importance,
    }

    log.info(f"[Round {round_num} | {split.upper()}]")
    log.info(f"  PR-AUC : {pr_auc:.4f}  (primary metric)")
    log.info(f"  F1     : {f1:.4f}")
    log.info(f"  Prec   : {precision:.4f}")
    log.info(f"  Recall : {recall:.4f}")
    log.info(f"  FPR    : {fpr:.4f}")
    log.info(f"  TP={tp} FP={fp} FN={fn} TN={tn}")

    if attack_breakdown:
        worst = attack_breakdown[:3]
        log.info(f"  Hardest-to-detect attacks:")
        for a in worst:
            log.info(f"    {a['attack_id']} detection_rate={a['detection_rate']:.2%} ({a['attack_name'][:40]})")

    return metrics


# -- Loop results tracker -------------------------------------------------------

def save_evaluation_report(metrics: dict, round_num: int) -> None:
    """Append this round's metrics to the cumulative loop_results.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    loop_csv = RESULTS_DIR / "loop_results.csv"

    row = {
        "round":           metrics["round"],
        "split":           metrics["split"],
        "pr_auc":          metrics["pr_auc"],
        "roc_auc":         metrics["roc_auc"],
        "f1":              metrics["f1"],
        "precision":       metrics["precision"],
        "recall":          metrics["recall"],
        "fpr":             metrics["fpr"],
        "true_positives":  metrics["true_positives"],
        "false_negatives": metrics["false_negatives"],
        "false_positives": metrics["false_positives"],
        "n_fraud":         metrics["n_fraud"],
    }

    if loop_csv.exists():
        existing = pd.read_csv(loop_csv)
        # Remove any existing row for same round+split
        existing = existing[~((existing["round"] == round_num) & (existing["split"] == metrics["split"]))]
        updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    else:
        updated = pd.DataFrame([row])

    updated = updated.sort_values(["round", "split"]).reset_index(drop=True)
    updated.to_csv(loop_csv, index=False)
    log.info(f"Loop results updated -> {loop_csv}")

    # Also save full metrics JSON
    full_path = RESULTS_DIR / f"metrics_round_{round_num}_{metrics['split']}.json"
    with open(full_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def load_loop_results() -> pd.DataFrame | None:
    """Load cumulative loop results CSV."""
    loop_csv = RESULTS_DIR / "loop_results.csv"
    if not loop_csv.exists():
        return None
    return pd.read_csv(loop_csv)


def get_false_negatives(
    xgb_model,
    X: np.ndarray,
    y_true: np.ndarray,
    fraud_df: pd.DataFrame,
    threshold: float = 0.30,
) -> pd.DataFrame:
    """
    Return fraud transactions that the classifier scored below threshold.
    Used by the adversarial loop to identify attacks that evaded detection.

    Args:
        threshold: Score below this = "evaded" (intentionally lower than 0.5
                   to catch borderline evasions)

    Returns:
        DataFrame of evaded attack rows with classifier_score column
    """
    fraud_mask  = y_true == 1
    X_fraud     = X[fraud_mask]
    df_fraud    = fraud_df[fraud_mask].copy()

    fraud_scores = xgb_model.predict_proba(X_fraud)[:, 1]
    evaded_mask  = fraud_scores < threshold

    df_evaded = df_fraud[evaded_mask].copy()
    df_evaded["classifier_score"] = fraud_scores[evaded_mask]

    log.info(f"False negatives: {evaded_mask.sum()} / {fraud_mask.sum()} fraud rows evaded (threshold={threshold})")

    if "attack_id" in df_evaded.columns:
        evasion_by_type = (
            df_evaded.groupby("attack_id")
            .agg(
                count=("classifier_score", "count"),
                avg_score=("classifier_score", "mean"),
            )
            .sort_values("avg_score")
        )
        log.info("Evasion by attack type:")
        for aid, row in evasion_by_type.iterrows():
            log.info(f"  {aid}: {int(row['count'])} evaded, avg_score={row['avg_score']:.3f}")

    return df_evaded
