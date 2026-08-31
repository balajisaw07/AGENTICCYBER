"""
defend/feature_engineering.py

Feature extraction and preprocessing for the fraud classifier.
Produces a clean feature matrix (X) and label vector (y) from
the synthetic dataset output by generate/synthetic_dataset.py.

All feature definitions are centralized here so the classifier,
evaluator, and explainer all use identical feature sets.
"""

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

log = logging.getLogger("feature_engineering")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

SYNTHETIC_PATH = PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset.parquet"

# -- Feature definitions --------------------------------------------------------

# Numeric features fed directly to the model
NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "amount_zscore",
    "velocity_1h",
    "velocity_24h",
    "tx_burst_ratio",
    "hour_of_day",
    "day_of_week",
    "sender_age_days",
    "is_round_amount",
]

# Boolean features (treated as 0/1 numeric)
BOOL_FEATURES = [
    "new_beneficiary",
    "is_weekend",
]

# Categorical features (ordinal encoded)
CATEGORICAL_FEATURES = [
    "channel",
    "merchant_category",
    "sender_country",
    "receiver_country",
    "device_type",
]

# Derived features computed on the fly
DERIVED_FEATURES = [
    "cross_border_flag",        # sender_country != receiver_country
    "is_night_transaction",     # hour_of_day in 22-6
    "is_new_account",           # sender_age_days < 30
    "amount_to_p95_ratio",      # amount / 95th percentile of legit
    "high_velocity_flag",       # velocity_1h > 5
]

# ALL features used in model training
ALL_FEATURES = NUMERIC_FEATURES + BOOL_FEATURES + CATEGORICAL_FEATURES + DERIVED_FEATURES

# Features that need special handling (not in raw dataset, must be computed)
TARGET_COLUMN = "is_fraud"


class FraudFeatureEngineer:
    """
    Transforms raw transaction DataFrame into model-ready feature matrix.
    Fits on training data, transforms on val/test.
    Persists encoder state for inference.
    """

    def __init__(self):
        self.categorical_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.float32,
        )
        self._legit_amount_p95: float | None = None
        self._is_fitted = False
        self.feature_names: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FraudFeatureEngineer":
        """
        Fit encoders on training data.
        Must be called before transform().

        Args:
            df: Training DataFrame (contains is_fraud column)
        """
        legit = df[df[TARGET_COLUMN] == 0]
        self._legit_amount_p95 = float(legit["amount"].quantile(0.95))

        # Fit categorical encoder
        cat_data = self._get_categorical_data(df)
        self.categorical_encoder.fit(cat_data)

        self._is_fitted = True
        # Build final feature name list
        self.feature_names = (
            NUMERIC_FEATURES
            + BOOL_FEATURES
            + CATEGORICAL_FEATURES
            + DERIVED_FEATURES
        )
        log.info(f"FeatureEngineer fitted. Total features: {len(self.feature_names)}")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform DataFrame into model feature matrix.

        Args:
            df: Raw transaction DataFrame

        Returns:
            np.ndarray of shape (n_rows, n_features)
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before transform()")

        df = df.copy()
        df = self._add_derived_features(df)

        # Numeric + bool
        numeric_arr = df[NUMERIC_FEATURES + BOOL_FEATURES].fillna(0).astype(np.float32).values

        # Categorical (ordinal encoded)
        cat_data = self._get_categorical_data(df)
        cat_arr  = self.categorical_encoder.transform(cat_data).astype(np.float32)

        # Derived
        derived_arr = df[DERIVED_FEATURES].fillna(0).astype(np.float32).values

        return np.hstack([numeric_arr, cat_arr, derived_arr])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived features that don't exist in the raw dataset."""
        df["cross_border_flag"] = (
            df.get("sender_country", "IN") != df.get("receiver_country", "IN")
        ).astype(np.float32)

        df["is_night_transaction"] = (
            (df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 6)
        ).astype(np.float32)

        df["is_new_account"] = (df["sender_age_days"] < 30).astype(np.float32)

        p95 = self._legit_amount_p95 or float(df["amount"].quantile(0.95))
        df["amount_to_p95_ratio"] = (df["amount"] / max(p95, 1.0)).clip(0, 50).astype(np.float32)

        df["high_velocity_flag"] = (df["velocity_1h"] > 5).astype(np.float32)

        # Ensure all bool features are 0/1
        for col in BOOL_FEATURES:
            if col in df.columns:
                df[col] = df[col].astype(np.float32)
            else:
                df[col] = 0.0

        # Ensure all numeric features exist
        for col in NUMERIC_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

        return df

    def _get_categorical_data(self, df: pd.DataFrame) -> np.ndarray:
        """Extract categorical columns, filling unknowns with 'unknown'."""
        out = []
        for col in CATEGORICAL_FEATURES:
            if col in df.columns:
                out.append(df[col].fillna("unknown").astype(str).values)
            else:
                out.append(np.full(len(df), "unknown", dtype=str))
        return np.column_stack(out)

    def get_feature_names(self) -> list[str]:
        """Return ordered list of feature names (same order as transform() output)."""
        return NUMERIC_FEATURES + BOOL_FEATURES + CATEGORICAL_FEATURES + DERIVED_FEATURES

    def save(self, path: Path) -> None:
        """Save encoder state to disk."""
        import pickle
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "categorical_encoder": self.categorical_encoder,
                "legit_amount_p95":    self._legit_amount_p95,
                "feature_names":       self.feature_names,
                "is_fitted":           self._is_fitted,
            }, f)
        log.info(f"FeatureEngineer saved -> {path}")

    @classmethod
    def load(cls, path: Path) -> "FraudFeatureEngineer":
        """Load encoder state from disk."""
        import pickle
        with open(path, "rb") as f:
            state = pickle.load(f)
        fe = cls()
        fe.categorical_encoder  = state["categorical_encoder"]
        fe._legit_amount_p95    = state["legit_amount_p95"]
        fe.feature_names        = state["feature_names"]
        fe._is_fitted           = state["is_fitted"]
        log.info(f"FeatureEngineer loaded from {path}")
        return fe


# -- Dataset splitting ---------------------------------------------------------

def load_and_split(
    data_path: Path = SYNTHETIC_PATH,
    test_size: float = 0.20,
    val_size:  float = 0.10,
    seed:      int   = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load synthetic dataset and split into train / val / test.
    Stratified by is_fraud to preserve fraud rate across splits.

    Returns:
        (train_df, val_df, test_df)
    """
    log.info(f"Loading dataset from {data_path}...")
    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    log.info(f"Dataset: {len(df):,} rows | fraud_rate={df['is_fraud'].mean():.3%}")

    # First split: train+val vs test
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["is_fraud"], random_state=seed
    )
    # Second split: train vs val
    val_fraction = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_fraction, stratify=train_val["is_fraud"], random_state=seed
    )

    log.info(f"Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")
    log.info(f"Train fraud rate: {train['is_fraud'].mean():.3%}")
    log.info(f"Val   fraud rate: {val['is_fraud'].mean():.3%}")
    log.info(f"Test  fraud rate: {test['is_fraud'].mean():.3%}")

    return train, val, test


def prepare_features(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
    save_encoder_path: Path | None = None,
) -> tuple:
    """
    Fit feature engineer on training data, transform all splits.

    Returns:
        (X_train, y_train, X_val, y_val, X_test, y_test, feature_engineer)
    """
    fe = FraudFeatureEngineer()

    X_train = fe.fit_transform(train_df)
    y_train = train_df[TARGET_COLUMN].values.astype(int)

    X_val   = fe.transform(val_df)
    y_val   = val_df[TARGET_COLUMN].values.astype(int)

    X_test  = fe.transform(test_df)
    y_test  = test_df[TARGET_COLUMN].values.astype(int)

    if save_encoder_path:
        fe.save(save_encoder_path)

    log.info(f"Feature matrix shape: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test, fe


if __name__ == "__main__":
    train_df, val_df, test_df = load_and_split()
    X_train, y_train, X_val, y_val, X_test, y_test, fe = prepare_features(
        train_df, val_df, test_df
    )
    print(f"\nFeature names ({len(fe.get_feature_names())}):")
    for name in fe.get_feature_names():
        print(f"  {name}")
