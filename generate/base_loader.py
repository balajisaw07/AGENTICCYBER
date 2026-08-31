"""
generate/base_loader.py

Loads the base transaction dataset.
Works in two modes:
  1. PaySim mode -- uses real PaySim CSV if available at data/raw/paysim.csv
  2. Synthetic base mode -- uses Gemini to understand real transaction
     distributions, then generates a statistically realistic base dataset
     without needing the CSV. This is the fallback when PaySim is not downloaded.

How to get PaySim (free, ~490MB):
  1. Create a Kaggle account at https://www.kaggle.com
  2. Go to: https://www.kaggle.com/datasets/ealaxi/paysim1
  3. Click Download -> PS_20174392719_1491204439457_log.csv
  4. Rename it to paysim.csv and place it at: data/raw/paysim.csv

Usage:
    from generate.base_loader import load_base_dataset
    df = load_base_dataset()
"""

import logging
import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from utils.llm_client import get_llm

log = logging.getLogger("base_loader")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

PAYSIM_PATH    = PROJECT_ROOT / os.getenv("PAYSIM_PATH", "data/raw/paysim.csv")
SYNTHETIC_BASE = PROJECT_ROOT / "data" / "base" / "synthetic_base.parquet"

# Standard column schema used throughout the pipeline
STANDARD_COLUMNS = [
    "transaction_id",    # Unique ID
    "timestamp",         # datetime
    "amount",            # float -- transaction amount (USD/INR)
    "channel",           # str -- card_not_present, upi, wallet, bnpl, etc.
    "merchant_category", # str -- electronics, grocery, transfer, etc.
    "sender_account",    # str -- anonymized account ID
    "receiver_account",  # str -- anonymized account ID
    "sender_country",    # str -- ISO 3166-1 alpha-2
    "receiver_country",  # str
    "new_beneficiary",   # bool -- first time sending to this receiver
    "hour_of_day",       # int 0-23
    "day_of_week",       # int 0-6
    "is_weekend",        # bool
    "is_fraud",          # int 0 or 1
    "sender_age_days",   # int -- how old the sender account is
    "device_type",       # str -- mobile, desktop, atm
]

# -- PaySim loader -------------------------------------------------------------

def _load_paysim(path: Path, sample_n: int | None = None) -> pd.DataFrame:
    """
    Load PaySim CSV and map to standard schema.
    PaySim columns: step, type, amount, nameOrig, oldbalanceOrg,
                    newbalanceOrig, nameDest, oldbalanceDest,
                    newbalanceDest, isFraud, isFlaggedFraud
    """
    log.info(f"Loading PaySim from {path}...")
    df = pd.read_csv(path, low_memory=False)

    if sample_n:
        # Stratified sample to preserve fraud rate
        fraud = df[df["isFraud"] == 1]
        legit = df[df["isFraud"] == 0].sample(
            n=min(sample_n - len(fraud), len(df[df["isFraud"] == 0])),
            random_state=42
        )
        df = pd.concat([fraud, legit]).sample(frac=1, random_state=42).reset_index(drop=True)
        log.info(f"Sampled {len(df)} rows (fraud rate: {df['isFraud'].mean():.3%})")

    # Channel mapping from PaySim type
    channel_map = {
        "PAYMENT":  "card_not_present",
        "TRANSFER": "wire_transfer",
        "CASH_OUT": "digital_wallet",
        "DEBIT":    "card_present",
        "CASH_IN":  "upi",
    }

    # Merchant category by type
    merchant_map = {
        "PAYMENT":  "retail",
        "TRANSFER": "transfer",
        "CASH_OUT": "cash_withdrawal",
        "DEBIT":    "grocery",
        "CASH_IN":  "deposit",
    }

    import hashlib
    def anon_id(x):
        return hashlib.sha256(str(x).encode()).hexdigest()[:12]

    df["timestamp"] = pd.to_datetime("2026-01-01") + pd.to_timedelta(df["step"], unit="h")

    out = pd.DataFrame({
        "transaction_id":    "TXN_" + df.index.astype(str).str.zfill(8),
        "timestamp":         df["timestamp"],
        "amount":            df["amount"].round(2),
        "channel":           df["type"].map(channel_map).fillna("card_not_present"),
        "merchant_category": df["type"].map(merchant_map).fillna("retail"),
        "sender_account":    df["nameOrig"].apply(anon_id),
        "receiver_account":  df["nameDest"].apply(anon_id),
        "sender_country":    "IN",
        "receiver_country":  "IN",
        "new_beneficiary":   (df["oldbalanceDest"] == 0).astype(bool),
        "hour_of_day":       df["timestamp"].dt.hour,
        "day_of_week":       df["timestamp"].dt.dayofweek,
        "is_weekend":        (df["timestamp"].dt.dayofweek >= 5),
        "is_fraud":          df["isFraud"].astype(int),
        "sender_age_days":   np.random.randint(10, 3650, size=len(df)),
        "device_type":       np.random.choice(["mobile", "desktop", "atm"], size=len(df),
                                              p=[0.65, 0.25, 0.10]),
    })

    log.info(f"PaySim loaded: {len(out)} rows, fraud_rate={out['is_fraud'].mean():.3%}")
    return out


# -- Gemini-powered synthetic base generator -----------------------------------

DISTRIBUTION_PROMPT = """
You are a payment systems data scientist. Generate realistic statistical parameters
for a base transaction dataset representing modern digital payment transactions 
(UPI, cards, wallets, BNPL) in India/Asia-Pacific markets.

Return ONLY this JSON with exact numeric values -- these will be used to programmatically
generate a synthetic dataset:

{
  "channels": {
    "upi":              {"weight": 0.40, "avg_amount": 850, "std_amount": 1200, "min_amount": 5, "max_amount": 100000},
    "card_not_present": {"weight": 0.25, "avg_amount": 3200, "std_amount": 4500, "min_amount": 50, "max_amount": 500000},
    "card_present":     {"weight": 0.15, "avg_amount": 1800, "std_amount": 2200, "min_amount": 10, "max_amount": 200000},
    "digital_wallet":   {"weight": 0.10, "avg_amount": 650, "std_amount": 800, "min_amount": 1, "max_amount": 50000},
    "bnpl":             {"weight": 0.05, "avg_amount": 4500, "std_amount": 3000, "min_amount": 500, "max_amount": 100000},
    "wire_transfer":    {"weight": 0.05, "avg_amount": 45000, "std_amount": 80000, "min_amount": 1000, "max_amount": 10000000}
  },
  "merchant_categories": {
    "grocery":          {"weight": 0.20, "channels": ["card_present", "upi", "digital_wallet"]},
    "retail":           {"weight": 0.18, "channels": ["card_not_present", "card_present", "upi"]},
    "food_delivery":    {"weight": 0.12, "channels": ["digital_wallet", "card_not_present", "upi"]},
    "fuel":             {"weight": 0.08, "channels": ["card_present", "upi"]},
    "electronics":      {"weight": 0.07, "channels": ["card_not_present", "bnpl"]},
    "travel":           {"weight": 0.06, "channels": ["card_not_present", "upi"]},
    "utilities":        {"weight": 0.05, "channels": ["upi", "card_not_present"]},
    "transfer":         {"weight": 0.10, "channels": ["upi", "wire_transfer"]},
    "entertainment":    {"weight": 0.04, "channels": ["card_not_present", "digital_wallet"]},
    "healthcare":       {"weight": 0.05, "channels": ["card_present", "upi"]},
    "education":        {"weight": 0.05, "channels": ["card_not_present", "bnpl"]}
  },
  "time_patterns": {
    "peak_hours": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "peak_hour_weight": 0.75,
    "weekend_volume_ratio": 0.85,
    "monthly_pattern": "uniform"
  },
  "account_behavior": {
    "new_beneficiary_rate": 0.08,
    "cross_border_rate": 0.03,
    "avg_account_age_days": 680,
    "std_account_age_days": 900,
    "device_split": {"mobile": 0.68, "desktop": 0.24, "atm": 0.08}
  },
  "fraud_base_rate": 0.008,
  "country_distribution": {
    "IN": 0.65, "SG": 0.08, "US": 0.06, "GB": 0.05, "AE": 0.04,
    "MY": 0.03, "AU": 0.03, "other": 0.06
  }
}

Make this realistic for a major digital payment processor handling 
50 million transactions per day across India and APAC.
"""


DEFAULT_DISTRIBUTIONS = {
  "channels": {
    "upi":              {"weight": 0.40, "avg_amount": 850, "std_amount": 1200, "min_amount": 5, "max_amount": 100000},
    "card_not_present": {"weight": 0.25, "avg_amount": 3200, "std_amount": 4500, "min_amount": 50, "max_amount": 500000},
    "card_present":     {"weight": 0.15, "avg_amount": 1800, "std_amount": 2200, "min_amount": 10, "max_amount": 200000},
    "digital_wallet":   {"weight": 0.10, "avg_amount": 650, "std_amount": 800, "min_amount": 1, "max_amount": 50000},
    "bnpl":             {"weight": 0.05, "avg_amount": 4500, "std_amount": 3000, "min_amount": 500, "max_amount": 100000},
    "wire_transfer":    {"weight": 0.05, "avg_amount": 45000, "std_amount": 80000, "min_amount": 1000, "max_amount": 10000000}
  },
  "merchant_categories": {
    "grocery":          {"weight": 0.20, "channels": ["card_present", "upi", "digital_wallet"]},
    "retail":           {"weight": 0.18, "channels": ["card_not_present", "card_present", "upi"]},
    "food_delivery":    {"weight": 0.12, "channels": ["digital_wallet", "card_not_present", "upi"]},
    "fuel":             {"weight": 0.08, "channels": ["card_present", "upi"]},
    "electronics":      {"weight": 0.07, "channels": ["card_not_present", "bnpl"]},
    "travel":           {"weight": 0.06, "channels": ["card_not_present", "upi"]},
    "utilities":        {"weight": 0.05, "channels": ["upi", "card_not_present"]},
    "transfer":         {"weight": 0.10, "channels": ["upi", "wire_transfer"]},
    "entertainment":    {"weight": 0.04, "channels": ["card_not_present", "digital_wallet"]},
    "healthcare":       {"weight": 0.05, "channels": ["card_present", "upi"]},
    "education":        {"weight": 0.05, "channels": ["card_not_present", "bnpl"]}
  },
  "time_patterns": {
    "peak_hours": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "peak_hour_weight": 0.75,
    "weekend_volume_ratio": 0.85,
    "monthly_pattern": "uniform"
  },
  "account_behavior": {
    "new_beneficiary_rate": 0.08,
    "cross_border_rate": 0.03,
    "avg_account_age_days": 680,
    "std_account_age_days": 900,
    "device_split": {"mobile": 0.68, "desktop": 0.24, "atm": 0.08}
  },
  "fraud_base_rate": 0.008,
  "country_distribution": {
    "IN": 0.65, "SG": 0.08, "US": 0.06, "GB": 0.05, "AE": 0.04,
    "MY": 0.03, "AU": 0.03, "other": 0.06
  }
}


def _generate_synthetic_base(n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Generate a realistic synthetic base dataset using Gemini-informed distributions.
    Called when PaySim is not available.
    """
    log.info("PaySim not found -- generating synthetic base from Gemini distributions...")
    
    try:
        llm = get_llm()
        log.info("  Querying Gemini for realistic distribution parameters...")
        params = llm.generate_json(DISTRIBUTION_PROMPT, temperature=0.3)
        log.info("  Gemini distributions received -- building dataset...")
    except Exception as exc:
        log.warning(f"  Gemini distribution query failed ({exc}) -- using default APAC distributions")
        params = DEFAULT_DISTRIBUTIONS

    channels_cfg       = params["channels"]
    merchant_cfg       = params["merchant_categories"]
    time_cfg           = params["time_patterns"]
    account_cfg        = params["account_behavior"]
    country_dist       = params["country_distribution"]
    fraud_base_rate    = params["fraud_base_rate"]

    # -- Channels ----------------------------------------------------------------
    channel_names   = list(channels_cfg.keys())
    channel_weights = np.array([channels_cfg[c]["weight"] for c in channel_names])
    channel_weights /= channel_weights.sum()
    channels = rng.choice(channel_names, size=n_rows, p=channel_weights)

    # -- Amounts (log-normal per channel) ----------------------------------------
    amounts = np.zeros(n_rows)
    for ch in channel_names:
        mask = channels == ch
        cfg = channels_cfg[ch]
        mu    = np.log(max(cfg["avg_amount"], 1))
        sigma = np.log1p(cfg["std_amount"] / max(cfg["avg_amount"], 1))
        raw   = rng.lognormal(mu, sigma, size=mask.sum())
        amounts[mask] = np.clip(raw, cfg["min_amount"], cfg["max_amount"])
    amounts = np.round(amounts, 2)

    # -- Timestamps (90-day window with hourly patterns) --------------------------
    start_ts = pd.Timestamp("2026-06-01")
    peak_hours = set(time_cfg["peak_hours"])
    total_seconds = 90 * 24 * 3600

    raw_offsets = rng.integers(0, total_seconds, size=n_rows)
    timestamps = pd.to_datetime(start_ts.value + raw_offsets * 1_000_000_000)
    hours = timestamps.hour

    # Resampling peak hours (rejection sampling light version)
    peak_weight = time_cfg["peak_hour_weight"]
    off_peak_mask = ~pd.Series(hours).isin(peak_hours).values
    flip = rng.random(n_rows) > peak_weight
    resample_mask = off_peak_mask & flip
    peak_hour_list = list(peak_hours)
    new_hours = rng.choice(peak_hour_list, size=resample_mask.sum())
    new_minute = rng.integers(0, 60, size=resample_mask.sum())
    new_second = rng.integers(0, 60, size=resample_mask.sum())
    new_offsets = (timestamps[resample_mask].normalize() +
                   pd.to_timedelta(new_hours * 3600 + new_minute * 60 + new_second, unit="s"))
    timestamps = pd.DatetimeIndex(timestamps)
    timestamps = timestamps.to_series()
    timestamps.iloc[resample_mask] = new_offsets.values
    timestamps = pd.DatetimeIndex(timestamps)

    # -- Merchant categories (channel-aware) --------------------------------------
    merchant_names = list(merchant_cfg.keys())
    merchant_categories = np.empty(n_rows, dtype=object)
    for i, ch in enumerate(channels):
        # Filter to merchants that support this channel
        valid = [m for m, cfg in merchant_cfg.items() if ch in cfg.get("channels", [])]
        if not valid:
            valid = merchant_names
        valid_weights = np.array([merchant_cfg[m]["weight"] for m in valid])
        valid_weights /= valid_weights.sum()
        merchant_categories[i] = rng.choice(valid, p=valid_weights)

    # -- Countries ----------------------------------------------------------------
    country_names = list(country_dist.keys())
    country_weights = np.array(list(country_dist.values()))
    country_weights[-1] = 1.0 - country_weights[:-1].sum()  # 'other' is residual
    country_weights = np.abs(country_weights) / np.abs(country_weights).sum()

    sender_countries   = rng.choice(country_names, size=n_rows, p=country_weights)
    # Cross-border: small subset has different receiver country
    cross_border = rng.random(n_rows) < account_cfg["cross_border_rate"]
    receiver_countries = sender_countries.copy()
    foreign_countries = [c for c in country_names if c not in ("other",)]
    receiver_countries[cross_border] = rng.choice(foreign_countries, size=cross_border.sum())

    # Replace 'other' with realistic country codes
    other_codes = ["JP", "KR", "TH", "PH", "ID", "VN", "HK", "TW"]
    sender_countries[sender_countries == "other"] = rng.choice(
        other_codes, size=(sender_countries == "other").sum()
    )
    receiver_countries[receiver_countries == "other"] = rng.choice(
        other_codes, size=(receiver_countries == "other").sum()
    )

    # -- Account IDs (realistic account pool) -------------------------------------
    n_accounts = max(5000, n_rows // 10)
    account_pool = [f"ACC_{i:07d}" for i in range(n_accounts)]
    sender_accounts   = rng.choice(account_pool, size=n_rows)
    receiver_accounts = rng.choice(account_pool, size=n_rows)

    # -- New beneficiary flag ------------------------------------------------------
    new_beneficiary = rng.random(n_rows) < account_cfg["new_beneficiary_rate"]

    # -- Account age --------------------------------------------------------------
    age_mu    = max(account_cfg["avg_account_age_days"], 30)
    age_sigma = account_cfg["std_account_age_days"]
    sender_age = np.clip(
        rng.normal(age_mu, age_sigma, n_rows).astype(int), 1, 5000
    )

    # -- Device type --------------------------------------------------------------
    device_split = account_cfg["device_split"]
    device_types = rng.choice(
        list(device_split.keys()), size=n_rows,
        p=list(device_split.values()),
    )

    # -- Base fraud labels (very low rate -- attack injector adds more) ------------
    is_fraud = (rng.random(n_rows) < fraud_base_rate).astype(int)

    df = pd.DataFrame({
        "transaction_id":    [f"TXN_{i:08d}" for i in range(n_rows)],
        "timestamp":         timestamps,
        "amount":            amounts,
        "channel":           channels,
        "merchant_category": merchant_categories,
        "sender_account":    sender_accounts,
        "receiver_account":  receiver_accounts,
        "sender_country":    sender_countries,
        "receiver_country":  receiver_countries,
        "new_beneficiary":   new_beneficiary,
        "hour_of_day":       pd.Series(timestamps).dt.hour.values,
        "day_of_week":       pd.Series(timestamps).dt.dayofweek.values,
        "is_weekend":        (pd.Series(timestamps).dt.dayofweek >= 5).values,
        "is_fraud":          is_fraud,
        "sender_age_days":   sender_age,
        "device_type":       device_types,
    })

    log.info(f"Synthetic base: {len(df)} rows, fraud_rate={df['is_fraud'].mean():.3%}")
    return df


# -- Public API ----------------------------------------------------------------

def load_base_dataset(
    n_rows: int = 100_000,
    use_cache: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load or generate the base transaction dataset.

    Priority:
      1. Cached synthetic_base.parquet (fast reload)
      2. PaySim CSV (if available)
      3. Gemini-generated synthetic base (fallback)

    Args:
        n_rows: Number of rows to load/generate (only applies to modes 1 and 3)
        use_cache: If True, cache generated data as parquet for fast reloads
        seed: Random seed for reproducibility

    Returns:
        DataFrame with STANDARD_COLUMNS schema
    """
    rng = np.random.default_rng(seed)

    # Check cache
    if use_cache and SYNTHETIC_BASE.exists():
        log.info(f"Loading cached base dataset from {SYNTHETIC_BASE}...")
        df = pd.read_parquet(SYNTHETIC_BASE)
        log.info(f"Cache hit: {len(df)} rows, fraud_rate={df['is_fraud'].mean():.3%}")
        return df

    # Try PaySim
    if PAYSIM_PATH.exists():
        df = _load_paysim(PAYSIM_PATH, sample_n=n_rows)
    else:
        log.warning(f"PaySim not found at {PAYSIM_PATH}")
        log.info("Using Gemini-powered synthetic base generator (PaySim fallback mode)")
        log.info("To use real data: see data/README.md for Kaggle download instructions")
        df = _generate_synthetic_base(n_rows, rng)

    # Ensure correct dtypes
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["is_fraud"]  = df["is_fraud"].astype(int)

    # Cache for next run
    if use_cache:
        SYNTHETIC_BASE.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(SYNTHETIC_BASE, index=False)
        log.info(f"Cached -> {SYNTHETIC_BASE}")

    return df


def get_distribution_stats(df: pd.DataFrame) -> dict:
    """
    Compute distribution statistics from the base dataset.
    Used by attack injector to make synthetic fraud statistically realistic.
    """
    legit = df[df["is_fraud"] == 0]
    return {
        "amount": {
            "mean":   float(legit["amount"].mean()),
            "std":    float(legit["amount"].std()),
            "median": float(legit["amount"].median()),
            "p25":    float(legit["amount"].quantile(0.25)),
            "p75":    float(legit["amount"].quantile(0.75)),
            "p95":    float(legit["amount"].quantile(0.95)),
            "p99":    float(legit["amount"].quantile(0.99)),
        },
        "channel_distribution":           legit["channel"].value_counts(normalize=True).to_dict(),
        "merchant_distribution":          legit["merchant_category"].value_counts(normalize=True).to_dict(),
        "hour_distribution":              legit["hour_of_day"].value_counts(normalize=True).to_dict(),
        "country_distribution":           legit["sender_country"].value_counts(normalize=True).to_dict(),
        "new_beneficiary_rate":           float(legit["new_beneficiary"].mean()),
        "avg_sender_age_days":            float(legit["sender_age_days"].mean()),
        "total_rows":                     len(df),
        "fraud_rate":                     float(df["is_fraud"].mean()),
    }


if __name__ == "__main__":
    import json
    df = load_base_dataset(n_rows=50_000)
    stats = get_distribution_stats(df)
    print(json.dumps(stats, indent=2))
    print(f"\nDataset shape: {df.shape}")
    print(df.dtypes)
