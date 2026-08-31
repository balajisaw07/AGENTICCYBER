"""
webapp/backend/main.py

FastAPI backend -- serves data to the web dashboard.
All responses are dynamically computed from actual pipeline outputs:
  - taxonomy.json (Pillar 1)
  - synthetic dataset + attack injector (Pillar 2)
  - trained models + evaluation metrics (Pillar 3)
  - loop_results.csv (Loop)

Usage:
    uvicorn webapp.backend.main:app --reload --port 8000
    # Or from project root:
    python -m uvicorn webapp.backend.main:app --reload
"""

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, AsyncGenerator

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

log = logging.getLogger("webapp")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

# -- Paths ---------------------------------------------------------------------
TAXONOMY_PATH    = PROJECT_ROOT / "identify" / "taxonomy.json"
SYNTHETIC_PATH   = PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset.parquet"
RESULTS_DIR      = PROJECT_ROOT / "data" / "results"
MODELS_DIR       = PROJECT_ROOT / "defend" / "models"

# -- App -----------------------------------------------------------------------

app = FastAPI(
    title="GenAI Fraud Shield API",
    description="Closed-loop GenAI fraud detection system -- Mastercard Hackathon 2026",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -- In-memory state ------------------------------------------------------------

_simulation_state: dict = {
    "running": False,
    "transactions": [],
    "stats": {"total": 0, "fraud": 0, "legit": 0},
}
_loop_running: bool = False


# -- Pydantic schemas -----------------------------------------------------------

class SimulationRequest(BaseModel):
    n_transactions: int = 50
    attack_ids: list[str] | None = None

class LoopRequest(BaseModel):
    n_rounds: int = 1


# -- Helper: load taxonomy -----------------------------------------------------

def _load_taxonomy() -> dict:
    if not TAXONOMY_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Taxonomy not found. Run: python identify/taxonomy_generator.py"
        )
    with open(TAXONOMY_PATH) as f:
        return json.load(f)


def _load_loop_results() -> list[dict]:
    loop_csv = RESULTS_DIR / "loop_results.csv"
    if not loop_csv.exists():
        return []
    df = pd.read_csv(loop_csv)
    return df.to_dict("records")


def _get_latest_round() -> int:
    """Find the highest trained round number."""
    models = list(MODELS_DIR.glob("xgboost_round_*.json"))
    if not models:
        return -1
    rounds = [int(p.stem.split("_")[-1]) for p in models]
    return max(rounds)


# -- Routes: Taxonomy (Pillar 1) -----------------------------------------------

@app.get("/api/taxonomy", summary="Get full attack taxonomy")
def get_taxonomy():
    """Returns all attack vectors with metadata."""
    return _load_taxonomy()


@app.get("/api/taxonomy/summary", summary="Get taxonomy summary stats")
def get_taxonomy_summary():
    """Returns category counts, difficulty distribution, channel coverage."""
    data = _load_taxonomy()
    attacks = data.get("attacks", [])

    categories: dict[str, int] = {}
    difficulties: dict[str, int] = {}
    channels: dict[str, int] = {}
    techniques: dict[str, int] = {}

    for atk in attacks:
        cat = atk.get("category", "Unknown")
        categories[cat] = categories.get(cat, 0) + 1

        diff = atk.get("detection_difficulty", "Unknown")
        difficulties[diff] = difficulties.get(diff, 0) + 1

        for ch in atk.get("channels", []):
            channels[ch] = channels.get(ch, 0) + 1

        tech = atk.get("genai_technique", "Unknown")
        techniques[tech] = techniques.get(tech, 0) + 1

    return {
        "total_attacks":          len(attacks),
        "categories":             categories,
        "difficulty_distribution": difficulties,
        "channels":               channels,
        "techniques":             techniques,
        "metadata":               data.get("metadata", {}),
    }


@app.get("/api/taxonomy/{attack_id}", summary="Get single attack vector")
def get_attack(attack_id: str):
    """Returns full details for one attack vector."""
    data = _load_taxonomy()
    for atk in data.get("attacks", []):
        if atk["id"].upper() == attack_id.upper():
            return atk
    raise HTTPException(status_code=404, detail=f"Attack {attack_id} not found")


# -- Routes: Simulation (Pillar 2) ---------------------------------------------

@app.post("/api/simulate", summary="Start a simulation run")
async def start_simulation(request: SimulationRequest, background_tasks: BackgroundTasks):
    """
    Trigger generation of synthetic transactions.
    Results stream via GET /api/simulation-stream (SSE).
    """
    global _simulation_state
    _simulation_state = {
        "running": True,
        "transactions": [],
        "stats": {"total": 0, "fraud": 0, "legit": 0},
    }

    background_tasks.add_task(
        _run_simulation,
        n_transactions=request.n_transactions,
        attack_ids=request.attack_ids,
    )

    return {"status": "started", "n_transactions": request.n_transactions}


async def _run_simulation(n_transactions: int, attack_ids: list[str] | None):
    """Background task: generate synthetic transactions and populate state."""
    global _simulation_state
    try:
        from generate.base_loader import load_base_dataset
        from generate.attack_injector import AttackInjector

        base_df = load_base_dataset(n_rows=5_000, use_cache=True)
        legit_df = base_df[base_df["is_fraud"] == 0].sample(
            n=min(n_transactions * 2, len(base_df)), random_state=42
        )

        injector = AttackInjector(base_df=legit_df)

        # Generate fraud rows
        fraud_df = injector.inject_all(
            n_per_attack=max(5, n_transactions // max(1, len(injector.attacks))),
            attack_ids=attack_ids,
        )

        # Sample legit rows
        legit_sample = legit_df.sample(
            n=min(n_transactions, len(legit_df)), random_state=99
        ).copy()

        # Combine and shuffle
        all_txns = pd.concat([
            fraud_df.head(n_transactions // 2),
            legit_sample.head(n_transactions // 2),
        ], ignore_index=True).sample(frac=1, random_state=42)

        for _, row in all_txns.iterrows():
            txn = {
                "transaction_id":    str(row.get("transaction_id", "")),
                "timestamp":         str(row.get("timestamp", ""))[:19],
                "amount":            round(float(row.get("amount", 0)), 2),
                "channel":           str(row.get("channel", "")),
                "merchant_category": str(row.get("merchant_category", "")),
                "sender_country":    str(row.get("sender_country", "")),
                "receiver_country":  str(row.get("receiver_country", "")),
                "is_fraud":          int(row.get("is_fraud", 0)),
                "attack_id":         str(row.get("attack_id", "")) if row.get("is_fraud") else None,
                "attack_name":       str(row.get("attack_name", "")) if row.get("is_fraud") else None,
                "device_type":       str(row.get("device_type", "")),
                "new_beneficiary":   bool(row.get("new_beneficiary", False)),
            }
            _simulation_state["transactions"].append(txn)
            _simulation_state["stats"]["total"] += 1
            if txn["is_fraud"]:
                _simulation_state["stats"]["fraud"] += 1
            else:
                _simulation_state["stats"]["legit"] += 1

            await asyncio.sleep(0.1)  # Stream with delay for visual effect

    except Exception as exc:
        log.error(f"Simulation error: {exc}")
    finally:
        _simulation_state["running"] = False


@app.get("/api/simulation-stream", summary="SSE stream of simulation transactions")
async def simulation_stream():
    """
    Server-Sent Events stream -- returns transactions as they're generated.
    Connect from frontend with EventSource('/api/simulation-stream').
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        sent = 0
        while True:
            txns = _simulation_state["transactions"]
            while sent < len(txns):
                txn = txns[sent]
                data = json.dumps(txn)
                yield f"data: {data}\n\n"
                sent += 1
                await asyncio.sleep(0.05)

            if not _simulation_state["running"] and sent >= len(txns):
                yield f"data: {json.dumps({'event': 'complete', 'stats': _simulation_state['stats']})}\n\n"
                break

            await asyncio.sleep(0.1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/api/simulation-status", summary="Get current simulation status")
def get_simulation_status():
    return {
        "running": _simulation_state["running"],
        "stats": _simulation_state["stats"],
        "n_transactions_ready": len(_simulation_state["transactions"]),
    }


# -- Routes: Detection (Pillar 3) ----------------------------------------------

@app.get("/api/metrics", summary="Get latest classifier evaluation metrics")
def get_metrics():
    """Returns metrics for the most recently trained model."""
    latest_round = _get_latest_round()
    if latest_round < 0:
        raise HTTPException(
            status_code=404,
            detail="No trained model found. Run: python defend/train_classifier.py"
        )

    metrics_file = RESULTS_DIR / f"metrics_round_{latest_round}_test.json"
    if not metrics_file.exists():
        # Try val split
        metrics_file = RESULTS_DIR / f"metrics_round_{latest_round}_val.json"

    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail=f"Metrics not found for round {latest_round}")

    with open(metrics_file) as f:
        return json.load(f)


@app.get("/api/metrics/round/{round_num}", summary="Get metrics for a specific round")
def get_metrics_by_round(round_num: int):
    metrics_file = RESULTS_DIR / f"metrics_round_{round_num}_test.json"
    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail=f"No metrics for round {round_num}")
    with open(metrics_file) as f:
        return json.load(f)


@app.get("/api/flagged-transactions", summary="Get recent fraud-flagged transactions")
def get_flagged_transactions(limit: int = 20, min_score: float = 0.5):
    """
    Returns recent transactions that were flagged as fraud by the classifier.
    Dynamically scored using the latest trained model.
    """
    latest_round = _get_latest_round()
    if latest_round < 0 or not SYNTHETIC_PATH.exists():
        return {"flagged": [], "note": "No model or dataset available yet"}

    try:
        import xgboost as xgb
        import pickle
        from defend.feature_engineering import FraudFeatureEngineer

        # Load model
        model = xgb.XGBClassifier()
        model.load_model(str(MODELS_DIR / f"xgboost_round_{latest_round}.json"))

        enc_path = MODELS_DIR / f"feature_encoder_round_{latest_round}.pkl"
        fe = FraudFeatureEngineer.load(enc_path)

        # Load a sample of dataset
        df = pd.read_parquet(SYNTHETIC_PATH).sample(n=min(5000, 5000), random_state=42)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        X = fe.transform(df)
        scores = model.predict_proba(X)[:, 1]

        df["fraud_score"] = scores
        flagged = df[df["fraud_score"] >= min_score].copy()
        flagged = flagged.sort_values("fraud_score", ascending=False).head(limit)

        result = []
        for _, row in flagged.iterrows():
            result.append({
                "transaction_id":    str(row.get("transaction_id", "")),
                "timestamp":         str(row.get("timestamp", ""))[:19],
                "amount":            round(float(row.get("amount", 0)), 2),
                "channel":           str(row.get("channel", "")),
                "merchant_category": str(row.get("merchant_category", "")),
                "fraud_score":       round(float(row["fraud_score"]), 4),
                "is_actual_fraud":   int(row.get("is_fraud", 0)),
                "attack_id":         str(row.get("attack_id", "")) if row.get("is_fraud") else None,
                "attack_name":       str(row.get("attack_name", "")) if row.get("is_fraud") else None,
                "sender_country":    str(row.get("sender_country", "")),
                "receiver_country":  str(row.get("receiver_country", "")),
                "device_type":       str(row.get("device_type", "")),
                "new_beneficiary":   bool(row.get("new_beneficiary", False)),
            })

        return {"flagged": result, "round": latest_round, "min_score": min_score}

    except Exception as exc:
        log.error(f"Error getting flagged transactions: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/explain/{transaction_id}", summary="Get LLM explanation for a transaction")
def explain_transaction(transaction_id: str):
    """
    Generates a Gemini LLM explanation for a specific flagged transaction.
    Uses SHAP + LLM to produce analyst-readable rationale.
    """
    latest_round = _get_latest_round()
    if latest_round < 0:
        raise HTTPException(status_code=404, detail="No trained model")

    try:
        import xgboost as xgb
        from defend.feature_engineering import FraudFeatureEngineer
        from defend.explainer import FraudExplainer

        df = pd.read_parquet(SYNTHETIC_PATH)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        txn_row = df[df["transaction_id"] == transaction_id]
        if txn_row.empty:
            raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found")

        enc_path = MODELS_DIR / f"feature_encoder_round_{latest_round}.pkl"
        fe = FraudFeatureEngineer.load(enc_path)

        model = xgb.XGBClassifier()
        model.load_model(str(MODELS_DIR / f"xgboost_round_{latest_round}.json"))

        X = fe.transform(txn_row)
        fraud_score = float(model.predict_proba(X)[0, 1])

        explainer = FraudExplainer(round_num=latest_round)
        explanation = explainer.explain(
            X_row=X[0],
            transaction=txn_row.iloc[0].to_dict(),
            feature_names=fe.get_feature_names(),
            fraud_score=fraud_score,
        )
        return explanation

    except HTTPException:
        raise
    except Exception as exc:
        log.error(f"Explanation error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# -- Routes: Loop --------------------------------------------------------------

@app.get("/api/loop-results", summary="Get all loop round results")
def get_loop_results():
    """Returns PR-AUC, F1, FPR per round for the loop improvement chart."""
    results = _load_loop_results()
    return {
        "rounds": results,
        "latest_round": _get_latest_round(),
        "summary": {
            "total_rounds": len({r.get("round") for r in results}),
            "pr_auc_improvement": (
                round(results[-1]["pr_auc"] - results[0]["pr_auc"], 6)
                if len(results) >= 2 else None
            ),
        }
    }


@app.post("/api/run-loop", summary="Trigger one adversarial loop round")
async def trigger_loop_round(request: LoopRequest, background_tasks: BackgroundTasks):
    """
    Start the adversarial loop in the background.
    Poll /api/loop-status for progress.
    """
    global _loop_running
    if _loop_running:
        return {"status": "already_running", "message": "Loop is already running"}

    background_tasks.add_task(_run_loop_background, n_rounds=request.n_rounds)
    return {"status": "started", "n_rounds": request.n_rounds}


async def _run_loop_background(n_rounds: int):
    global _loop_running
    _loop_running = True
    try:
        from loop.loop_orchestrator import run_adversarial_loop
        latest = _get_latest_round()
        start_round = max(0, latest + 1)
        run_adversarial_loop(n_rounds=n_rounds, start_round=start_round)
    except Exception as exc:
        log.error(f"Loop error: {exc}")
    finally:
        _loop_running = False


@app.get("/api/loop-status", summary="Get adversarial loop status")
def get_loop_status():
    return {
        "running": _loop_running,
        "latest_round": _get_latest_round(),
        "results": _load_loop_results(),
    }


# -- Health check --------------------------------------------------------------

@app.get("/health", summary="Health check")
def health_check():
    return {
        "status": "ok",
        "taxonomy_ready": TAXONOMY_PATH.exists(),
        "dataset_ready": SYNTHETIC_PATH.exists(),
        "model_ready": _get_latest_round() >= 0,
        "latest_model_round": _get_latest_round(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


from fastapi.staticfiles import StaticFiles

FRONTEND_DIR = PROJECT_ROOT / "webapp" / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

