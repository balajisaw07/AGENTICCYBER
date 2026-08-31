"""
generate/attack_injector.py

Reads taxonomy.json and injects attack patterns into the base dataset.
Every attack vector's injection_params (written by Gemini) drives the
statistical shape of that attack's synthetic transactions.

Dynamic: If injection_params for an attack are incomplete, Gemini is
         asked to fill the gaps before generation begins.

Usage:
    from generate.attack_injector import AttackInjector
    injector = AttackInjector(base_df, taxonomy_path)
    fraud_df = injector.inject_all(n_per_attack=125)
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from utils.llm_client import get_llm

log = logging.getLogger("attack_injector")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

TAXONOMY_PATH = PROJECT_ROOT / "identify" / "taxonomy.json"

# -- Gemini-powered param enrichment -------------------------------------------

PARAM_ENRICHMENT_PROMPT = """
You are a payment fraud data scientist. This attack vector has incomplete
injection_params. Fill in ALL missing numeric parameters so a data generator
can create realistic synthetic transactions for this attack.

Attack:
{attack_json}

Current injection_params (may be incomplete):
{current_params}

Return ONLY the complete, updated injection_params as a JSON object.
Every field below must be present with realistic numeric values:

{{
  "description": "1 sentence summary of this attack's transaction pattern",
  "amount_range_min": <number - minimum transaction amount>,
  "amount_range_max": <number - maximum transaction amount>,
  "amount_distribution": "lognormal | uniform | bimodal | fixed",
  "velocity_per_hour_min": <int - min transactions per hour during attack>,
  "velocity_per_hour_max": <int - max transactions per hour during attack>,
  "new_beneficiary_probability": <float 0-1>,
  "cross_border_probability": <float 0-1>,
  "night_transaction_probability": <float 0-1 - probability of 22:00-06:00>,
  "high_entropy_device_probability": <float 0-1 - VPN/spoofed device>,
  "buildup_period_days": <int - 0 if no buildup, otherwise days of low activity>,
  "channels": [<list of payment channel strings>],
  "merchant_categories": [<list of merchant category strings>],
  "sender_age_days_max": <int - max account age, lower = newer account>,
  "round_amount_probability": <float 0-1 - probability of round number amounts>,
  "special_params": {{}}
}}
"""


def enrich_injection_params(attack: dict) -> dict:
    """
    If injection_params are missing key fields, ask Gemini to fill them.
    Returns enriched injection_params dict.
    """
    params = attack.get("injection_params", {})
    required_numeric = [
        "amount_range_min", "amount_range_max",
        "velocity_per_hour_min", "velocity_per_hour_max",
        "new_beneficiary_probability", "night_transaction_probability",
    ]
    missing = [k for k in required_numeric if k not in params or params[k] is None]

    if not missing:
        return params  # Already complete

    log.info(f"  Enriching injection_params for {attack['id']} (missing: {missing})")
    llm = get_llm()
    prompt = PARAM_ENRICHMENT_PROMPT.format(
        attack_json=json.dumps(attack, indent=2),
        current_params=json.dumps(params, indent=2),
    )
    try:
        enriched = llm.generate_json(prompt, temperature=0.3)
        # Merge -- don't overwrite valid existing values
        for k, v in enriched.items():
            if k not in params or params[k] is None:
                params[k] = v
        return params
    except Exception as exc:
        log.warning(f"  Enrichment failed for {attack['id']}: {exc} -- using defaults")
        return _default_params(attack)


def _default_params(attack: dict) -> dict:
    """Sensible defaults when Gemini enrichment fails."""
    return {
        "description": attack.get("name", "Unknown attack"),
        "amount_range_min": 100,
        "amount_range_max": 50000,
        "amount_distribution": "lognormal",
        "velocity_per_hour_min": 1,
        "velocity_per_hour_max": 8,
        "new_beneficiary_probability": 0.6,
        "cross_border_probability": 0.15,
        "night_transaction_probability": 0.25,
        "high_entropy_device_probability": 0.4,
        "buildup_period_days": 0,
        "channels": attack.get("channels", ["card_not_present"]),
        "merchant_categories": ["retail", "transfer"],
        "sender_age_days_max": 365,
        "round_amount_probability": 0.15,
        "special_params": {},
    }


# -- Amount generation ----------------------------------------------------------

def generate_amounts(
    params: dict,
    n: int,
    rng: np.random.Generator,
    base_stats: dict,
) -> np.ndarray:
    """
    Generate transaction amounts matching the attack's distribution.
    Anchored to real distribution from base dataset.
    """
    lo  = float(params.get("amount_range_min", 100))
    hi  = float(params.get("amount_range_max", 50000))
    dist = params.get("amount_distribution", "lognormal")

    if dist == "lognormal":
        mid = (lo + hi) / 2
        sigma = 0.8
        mu = np.log(max(mid, 1))
        amounts = rng.lognormal(mu, sigma, n)
    elif dist == "bimodal":
        # Two-mode: small test transactions + large payload
        small_n = int(n * 0.7)
        large_n = n - small_n
        small = rng.uniform(lo, lo * 3, small_n)
        large = rng.uniform(hi * 0.5, hi, large_n)
        amounts = np.concatenate([small, large])
        rng.shuffle(amounts)
    elif dist == "fixed":
        mid = (lo + hi) / 2
        amounts = rng.normal(mid, mid * 0.05, n)
    else:  # uniform
        amounts = rng.uniform(lo, hi, n)

    amounts = np.clip(amounts, lo, hi)

    # Apply round-number probability (fraud telltale)
    round_prob = float(params.get("round_amount_probability", 0.1))
    round_mask = rng.random(n) < round_prob
    amounts[round_mask] = np.round(amounts[round_mask], -2)  # Round to nearest 100

    return np.round(amounts, 2)


# -- Timestamp generation -------------------------------------------------------

def generate_timestamps(
    params: dict,
    n: int,
    rng: np.random.Generator,
    base_df: pd.DataFrame,
) -> pd.DatetimeIndex:
    """
    Generate attack timestamps biased toward the attack's timing pattern.
    Uses the base dataset's date range so attacks blend in temporally.
    """
    night_prob = float(params.get("night_transaction_probability", 0.2))

    min_ts = base_df["timestamp"].min()
    max_ts = base_df["timestamp"].max()
    date_range_s = int((max_ts - min_ts).total_seconds())
    if date_range_s <= 0:
        date_range_s = 90 * 86400

    # Random date offsets
    day_offsets = rng.integers(0, date_range_s, n)
    timestamps = pd.to_datetime(min_ts.value + day_offsets * 1_000_000_000)

    # Bias hours toward night / business hours
    night_mask = rng.random(n) < night_prob
    night_hours = rng.integers(22, 30, size=night_mask.sum()) % 24  # 22-05
    night_minutes = rng.integers(0, 60, size=night_mask.sum())

    day_hours = rng.integers(9, 22, size=(~night_mask).sum())
    day_minutes = rng.integers(0, 60, size=(~night_mask).sum())

    ts_list = list(timestamps)
    night_idx = np.where(night_mask)[0]
    day_idx = np.where(~night_mask)[0]

    for i, idx in enumerate(night_idx):
        ts_list[idx] = ts_list[idx].normalize() + pd.Timedelta(
            hours=int(night_hours[i]), minutes=int(night_minutes[i])
        )
    for i, idx in enumerate(day_idx):
        ts_list[idx] = ts_list[idx].normalize() + pd.Timedelta(
            hours=int(day_hours[i]), minutes=int(day_minutes[i])
        )

    return pd.DatetimeIndex(ts_list)


# -- Account / metadata generation ---------------------------------------------

def generate_accounts(
    params: dict,
    n: int,
    rng: np.random.Generator,
    base_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate sender/receiver accounts, countries, devices, and account ages.
    Returns: sender_accounts, receiver_accounts, sender_countries, receiver_countries, device_types
    """
    age_max = int(params.get("sender_age_days_max", 365))
    high_entropy_prob = float(params.get("high_entropy_device_probability", 0.4))
    cross_border_prob = float(params.get("cross_border_probability", 0.15))

    # Sender accounts -- prefer newer accounts (fraud accounts are often new)
    n_accounts = max(100, len(base_df) // 20)
    sender_pool = [f"FRAUD_ACC_{i:06d}" for i in range(n_accounts)]
    sender_accounts = rng.choice(sender_pool, size=n)

    # Receiver accounts -- mix of mule accounts and real accounts
    real_receivers = base_df["receiver_account"].unique()
    mule_receivers = [f"MULE_{i:06d}" for i in range(500)]
    all_receivers  = np.concatenate([real_receivers[:1000], mule_receivers])
    receiver_accounts = rng.choice(all_receivers, size=n)

    # Countries
    country_pool = base_df["sender_country"].value_counts().index.tolist()
    if not country_pool:
        country_pool = ["IN"]
    sender_countries = rng.choice(country_pool, size=n)

    cross_border = rng.random(n) < cross_border_prob
    receiver_countries = sender_countries.copy()
    foreign_pool = ["US", "GB", "SG", "AE", "CN", "RU", "NG", "BR"]
    receiver_countries[cross_border] = rng.choice(foreign_pool, size=cross_border.sum())

    # Devices -- high entropy = VPN/spoofed
    devices = np.where(
        rng.random(n) < high_entropy_prob,
        "vpn_mobile",
        rng.choice(["mobile", "desktop", "atm"], size=n, p=[0.6, 0.3, 0.1]),
    )

    return sender_accounts, receiver_accounts, sender_countries, receiver_countries, devices


# -- Core injector class -------------------------------------------------------

class AttackInjector:
    """
    Generates synthetic fraud transactions for each attack in the taxonomy.
    All parameters come from taxonomy.json injection_params (Gemini-generated).
    """

    def __init__(
        self,
        base_df: pd.DataFrame,
        taxonomy_path: Path = TAXONOMY_PATH,
        seed: int = 42,
    ):
        self.base_df = base_df
        self.rng = np.random.default_rng(seed)
        self.base_stats = self._compute_base_stats()

        with open(taxonomy_path, "r", encoding="utf-8") as f:
            tax_data = json.load(f)
        self.attacks = tax_data.get("attacks", [])
        log.info(f"Loaded {len(self.attacks)} attacks from taxonomy")

    def _compute_base_stats(self) -> dict:
        legit = self.base_df[self.base_df["is_fraud"] == 0]
        return {
            "amount_mean":   float(legit["amount"].mean()),
            "amount_std":    float(legit["amount"].std()),
            "amount_p95":    float(legit["amount"].quantile(0.95)),
        }

    def inject_single(self, attack: dict, n: int) -> pd.DataFrame:
        """
        Generate n synthetic fraud transactions for one attack vector.
        Enriches injection_params via Gemini if incomplete.
        """
        params = enrich_injection_params(attack)

        # Channels for this attack
        channels_available = params.get("channels", attack.get("channels", ["card_not_present"]))
        if not channels_available:
            channels_available = ["card_not_present"]

        # Merchant categories
        merchants = params.get("merchant_categories", ["retail"])
        if not merchants:
            merchants = ["retail"]

        # Generate each field
        amounts    = generate_amounts(params, n, self.rng, self.base_stats)
        timestamps = generate_timestamps(params, n, self.rng, self.base_df)
        sender_acc, recv_acc, s_country, r_country, devices = generate_accounts(
            params, n, self.rng, self.base_df
        )

        channels = self.rng.choice(channels_available, size=n)
        merch    = self.rng.choice(merchants, size=n)

        new_benef = self.rng.random(n) < float(params.get("new_beneficiary_probability", 0.6))

        # Account ages -- fraud accounts tend to be newer
        age_max = int(params.get("sender_age_days_max", 180))
        ages = self.rng.integers(1, max(age_max, 2), size=n)

        ts_series = pd.Series(timestamps)

        df = pd.DataFrame({
            "transaction_id":    [f"SYN_{attack['id']}_{i:06d}" for i in range(n)],
            "timestamp":         timestamps,
            "amount":            amounts,
            "channel":           channels,
            "merchant_category": merch,
            "sender_account":    sender_acc,
            "receiver_account":  recv_acc,
            "sender_country":    s_country,
            "receiver_country":  r_country,
            "new_beneficiary":   new_benef,
            "hour_of_day":       ts_series.dt.hour.values,
            "day_of_week":       ts_series.dt.dayofweek.values,
            "is_weekend":        (ts_series.dt.dayofweek >= 5).values,
            "is_fraud":          1,
            "attack_id":         attack["id"],
            "attack_name":       attack["name"],
            "attack_category":   attack["category"],
            "detection_difficulty": attack.get("detection_difficulty", "Medium"),
            "sender_age_days":   ages,
            "device_type":       devices,
        })

        return df

    def inject_all(
        self,
        n_per_attack: int = 125,
        attack_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Inject all attacks (or a subset) and return combined fraud DataFrame.

        Args:
            n_per_attack: Synthetic fraud samples per attack type
            attack_ids: Optional list of attack IDs to generate (None = all)

        Returns:
            DataFrame with is_fraud=1 for all rows
        """
        attacks_to_run = self.attacks
        if attack_ids:
            attacks_to_run = [a for a in self.attacks if a["id"] in attack_ids]

        log.info(f"Injecting {len(attacks_to_run)} attack types × {n_per_attack} samples each")
        log.info(f"Expected fraud rows: {len(attacks_to_run) * n_per_attack:,}")

        all_fraud: list[pd.DataFrame] = []
        for i, attack in enumerate(attacks_to_run, 1):
            log.info(f"  [{i:2d}/{len(attacks_to_run)}] {attack['id']} -- {attack['name'][:50]}")
            try:
                fraud_batch = self.inject_single(attack, n_per_attack)
                all_fraud.append(fraud_batch)
            except Exception as exc:
                log.error(f"  Failed to inject {attack['id']}: {exc}")

        if not all_fraud:
            raise RuntimeError("No attacks were successfully injected")

        combined = pd.concat(all_fraud, ignore_index=True)
        log.info(f"Total fraud generated: {len(combined):,} rows")
        return combined

    def get_attack_summary(self) -> pd.DataFrame:
        """Return a DataFrame summarizing attack distribution."""
        rows = []
        for atk in self.attacks:
            rows.append({
                "id": atk["id"],
                "name": atk["name"],
                "category": atk["category"],
                "channels": ", ".join(atk.get("channels", [])),
                "difficulty": atk.get("detection_difficulty", "?"),
                "genai_technique": atk.get("genai_technique", "?"),
            })
        return pd.DataFrame(rows)
