# Defense Model Documentation

## Overview

The defense layer is a multi-stage fraud detection pipeline combining:
1. **Primary Classifier**: XGBoost/LightGBM gradient-boosted tree — fast, strong, retrain-friendly
2. **Anomaly Detector**: Isolation Forest — catches novel attacks without labeled precedent
3. **Explainability Layer**: SHAP feature attribution + LLM reasoning for human-readable explanations

---

## 1. Feature Engineering

### 1.1 Raw Features (from dataset)
| Feature | Type | Description |
|---------|------|-------------|
| `amount` | Numeric | Transaction amount |
| `timestamp` | DateTime | Transaction time |
| `channel` | Categorical | Payment rail (card/UPI/wallet/etc.) |
| `merchant_category` | Categorical | MCC code / merchant type |
| `sender_country` | Categorical | Originating country |
| `receiver_country` | Categorical | Destination country |
| `device_fingerprint` | String/Hash | Device identifier |
| `ip_address` | String | Transaction IP |

### 1.2 Engineered Features (key for fraud detection)
| Feature | Formula | Fraud Signal |
|---------|---------|-------------|
| `velocity_1h` | Count of transactions in last 1 hour per sender | High velocity = card testing |
| `velocity_24h` | Count of transactions in last 24h per sender | Elevated daily activity |
| `amount_zscore` | `(amount - sender_mean_amount) / sender_std_amount` | Unusually large transaction |
| `new_beneficiary_flag` | 1 if receiver seen < 7 days | First-time payee = higher risk |
| `time_since_last_tx` | Seconds since sender's previous transaction | Burst patterns |
| `cross_border_flag` | 1 if sender_country ≠ receiver_country | International = higher risk |
| `hour_of_day` | Hour extracted from timestamp | Late night = higher risk |
| `day_of_week` | Day extracted (0=Mon, 6=Sun) | Weekend patterns |
| `amount_round_flag` | 1 if amount is a round number | Round numbers suggest testing |
| `device_entropy` | Shannon entropy of device_fingerprint | High entropy = VPN/spoofed |
| `sender_age_days` | Days since account opening | New accounts = higher risk |
| `tx_count_ratio_1h_24h` | `velocity_1h / (velocity_24h + 1)` | Sudden burst ratio |
| `is_night_transaction` | 1 if hour ∈ [22, 6] | Off-hours activity |
| `merchant_novelty_flag` | 1 if merchant not seen by sender before | First-time merchant |

### 1.3 Feature Encoding
```python
# Categorical encoding strategy
categorical_features = ['channel', 'merchant_category', 'sender_country', 'receiver_country']
encoder = TargetEncoder()  # Target encoding for high-cardinality categoricals
# Note: Target encoding must be fit only on training data to prevent leakage
```

---

## 2. Primary Classifier: XGBoost

### 2.1 Model Configuration

```python
import xgboost as xgb

model_params = {
    # Tree parameters
    'n_estimators': 500,
    'max_depth': 6,
    'min_child_weight': 5,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    
    # Regularization
    'reg_alpha': 0.1,       # L1 regularization
    'reg_lambda': 1.0,      # L2 regularization
    
    # Imbalanced data handling
    'scale_pos_weight': 50,  # ~50:1 negative:positive ratio
    # scale_pos_weight = n_legit / n_fraud
    
    # Training
    'learning_rate': 0.05,
    'early_stopping_rounds': 50,
    'eval_metric': ['aucpr', 'logloss'],  # PR-AUC as primary metric
    
    # Reproducibility
    'random_state': 42,
    'n_jobs': -1
}
```

### 2.2 Why XGBoost over alternatives

| Model | Speed | Fraud Performance | Interpretability | Retrain Cost |
|-------|-------|-------------------|-----------------|--------------|
| **XGBoost** | ⚡ Fast | 🟢 Excellent | 🟢 SHAP support | ⚡ Seconds |
| LightGBM | ⚡ Faster | 🟢 Excellent | 🟢 SHAP support | ⚡ Seconds |
| Random Forest | 🟡 Medium | 🟡 Good | 🟡 OK | 🟡 Minutes |
| Neural Network | 🔴 Slow | 🟢 Excellent (with tuning) | 🔴 Black box | 🔴 Hours |
| Logistic Regression | ⚡ Fastest | 🔴 Poor | 🟢 Excellent | ⚡ Seconds |

**Decision**: XGBoost is the right choice because the adversarial loop requires **rapid retraining** each round. Seconds vs. hours matters when running 3–4 loop rounds.

### 2.3 Training Pipeline

```python
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

def train_classifier(X_train, y_train, X_val, y_val, round_num=0):
    """
    Train XGBoost classifier for a given loop round.
    
    Args:
        round_num: Which adversarial loop round this is (0 = baseline)
    
    Returns:
        Trained model + evaluation metrics
    """
    # Handle class imbalance
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    model = xgb.XGBClassifier(
        **model_params,
        scale_pos_weight=scale_pos_weight
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100
    )
    
    # Evaluate
    metrics = evaluate_model(model, X_val, y_val, round_num)
    
    # Save model
    model.save_model(f'defend/models/xgboost_round_{round_num}.json')
    
    return model, metrics
```

---

## 3. Evaluation Metrics

### 3.1 Primary Metrics (what judges will check)

| Metric | Why We Use It | Target |
|--------|--------------|--------|
| **PR-AUC** | Best metric for imbalanced fraud; ROC-AUC is misleadingly optimistic | > 0.85 |
| **F1-Score** (fraud class) | Harmonic mean of precision and recall | > 0.80 |
| **Precision** (fraud class) | % of flagged transactions that are actually fraud | > 0.75 |
| **Recall** (fraud class) | % of actual fraud that was caught | > 0.85 |
| **False Positive Rate** | % of legitimate transactions incorrectly flagged | < 5% |

### 3.2 Why PR-AUC, Not ROC-AUC

```
Suppose: 1000 transactions, 10 are fraud (1% rate)
A model that flags everything as "not fraud":
  - ROC-AUC: ~0.50 (random)
  - PR-AUC: ~0.01 (correctly shows uselessness)

A naive model that flags 100 transactions, 9 of which are fraud:
  - ROC-AUC: ~0.94 (looks great!)
  - PR-AUC: ~0.72 (more honest — precision is only 9%)
```

**Key message for judges**: We report PR-AUC as our primary metric because fraud is rare and false positives have real customer impact. A high ROC-AUC doesn't mean a fraud model is actually useful.

### 3.3 Evaluation Code

```python
from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    f1_score, confusion_matrix, roc_auc_score
)

def evaluate_model(model, X_val, y_val, round_num, threshold=0.5):
    y_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Precision-Recall
    precision, recall, thresholds = precision_recall_curve(y_val, y_proba)
    pr_auc = average_precision_score(y_val, y_proba)
    
    # F1 at threshold
    f1 = f1_score(y_val, y_pred)
    
    # Confusion Matrix
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)  # False Positive Rate
    
    # ROC-AUC (reported for completeness, not primary metric)
    roc_auc = roc_auc_score(y_val, y_proba)
    
    metrics = {
        'round': round_num,
        'pr_auc': pr_auc,
        'f1': f1,
        'precision': precision_score(y_val, y_pred),
        'recall': recall_score(y_val, y_pred),
        'fpr': fpr,
        'roc_auc': roc_auc,
        'true_positives': tp,
        'false_negatives': fn,
        'false_positives': fp
    }
    
    print(f"\nRound {round_num} Results:")
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  FPR:       {fpr:.4f}")
    
    return metrics
```

---

## 4. Secondary Model: Isolation Forest (Anomaly Detection)

### 4.1 Purpose
The Isolation Forest runs **in parallel** with XGBoost to catch:
- Novel attack types not in the taxonomy (zero-day attacks)
- Attacks where the adversarial loop hasn't yet generated labeled training examples
- Edge cases that fall outside the classifier's decision boundaries

### 4.2 Configuration

```python
from sklearn.ensemble import IsolationForest

anomaly_model = IsolationForest(
    n_estimators=200,
    contamination=0.01,    # Expected fraud rate
    max_samples='auto',
    random_state=42,
    n_jobs=-1
)

# Train ONLY on legitimate transactions (unsupervised)
legit_transactions = X_train[y_train == 0]
anomaly_model.fit(legit_transactions)
```

### 4.3 Ensemble Strategy

```python
def ensemble_predict(xgb_model, iso_model, X, threshold=0.5):
    """
    Ensemble: flag if XGBoost scores high OR Isolation Forest says anomaly
    """
    xgb_proba = xgb_model.predict_proba(X)[:, 1]
    iso_scores = iso_model.score_samples(X)  # More negative = more anomalous
    iso_flag = iso_scores < iso_model.threshold_  # Anomaly if below threshold
    
    # Ensemble: XGBoost primary, IsoForest secondary
    final_flag = (xgb_proba >= threshold) | iso_flag
    
    return final_flag, xgb_proba, iso_scores
```

---

## 5. Explainability Layer

### 5.1 SHAP Feature Attribution

```python
import shap

explainer = shap.TreeExplainer(xgb_model)

def explain_prediction(transaction_features, prediction_proba):
    """
    Generate SHAP explanation for a flagged transaction.
    """
    shap_values = explainer.shap_values(transaction_features)
    
    # Get top 5 contributing features
    feature_importance = pd.Series(
        shap_values[0], 
        index=feature_names
    ).abs().sort_values(ascending=False).head(5)
    
    return {
        'fraud_probability': prediction_proba,
        'top_features': feature_importance.to_dict(),
        'shap_values': shap_values[0].tolist()
    }
```

### 5.2 LLM Explanation Generation

```python
def generate_fraud_rationale(transaction, shap_explanation, attack_type=None):
    """
    Generate human-readable fraud rationale from SHAP values.
    Designed for fraud analyst consumption.
    """
    
    # Format SHAP features for LLM
    feature_text = "\n".join([
        f"- {feature}: {value:+.3f} ({'increases' if value > 0 else 'decreases'} fraud probability)"
        for feature, value in shap_explanation['top_features'].items()
    ])
    
    prompt = f"""You are a fraud analyst assistant. A transaction has been flagged with 
    {shap_explanation['fraud_probability']:.1%} fraud probability.
    
    Transaction details:
    - Amount: {transaction['amount']} {transaction['currency']}
    - Channel: {transaction['channel']}
    - Merchant: {transaction['merchant_category']}
    - Time: {transaction['timestamp']}
    - New beneficiary: {transaction['new_beneficiary_flag']}
    
    Key factors driving this score:
    {feature_text}
    
    Write a 2-3 sentence fraud rationale in plain English that a fraud analyst 
    could use to decide whether to block this transaction. Be specific about 
    which factors are most concerning and what attack pattern this resembles."""
    
    response = llm_client.chat(prompt)
    return response.content
```

### 5.3 Example LLM Explanation Output

```
🚨 FRAUD ALERT (92.3% confidence)

Transaction: ₹18,500 → Electronics merchant (new)
Sender: ACC_0023491 | Time: 14:23 IST

Fraud Rationale:
This transaction shows a classic synthetic identity bust-out pattern. The account 
has maintained low-value grocery and pharmacy purchases for 47 days, then suddenly 
attempted an ₹18,500 electronics purchase at a first-time merchant — a behavioral 
shift that strongly indicates credit-building fraud followed by bust-out exploitation. 
The transaction originates from a high-entropy device fingerprint consistent with 
VPN usage, further elevating the risk score.

Top Risk Factors:
• amount_zscore: +4.2σ above account's historical mean
• merchant_novelty_flag: First electronics purchase in account lifetime  
• sender_age_days: Account opened 48 days ago (high-risk new account)
• device_entropy: 7.8 bits (VPN/spoofed device likely)
• velocity_24h: 0 (unusual — no warmup today before burst)

Recommended Action: BLOCK and refer to manual review
```

---

## 6. Expected Results (Baseline Estimates)

Based on similar public benchmarks on PaySim and IEEE-CIS:

| Metric | Baseline (Round 0) | After Loop Round 3 | Target |
|--------|-------------------|-------------------|--------|
| PR-AUC | 0.87 | 0.91 | > 0.85 |
| F1-Score | 0.81 | 0.86 | > 0.80 |
| Precision | 0.78 | 0.84 | > 0.75 |
| Recall | 0.85 | 0.89 | > 0.85 |
| FPR | 3.2% | 2.1% | < 5.0% |

> **Note**: Actual results will be filled in after training completes and will replace these estimates.

---

## 7. Model Artifacts

```
defend/models/
├── xgboost_round_0.json       ← Baseline model
├── xgboost_round_1.json       ← After first loop iteration
├── xgboost_round_2.json       ← After second loop iteration
├── xgboost_round_3.json       ← Final model
├── isolation_forest.pkl        ← Anomaly detection model
├── target_encoder.pkl          ← Categorical encoder
├── feature_names.json          ← Feature list (for inference)
└── evaluation_results.json     ← All metrics per round
```

---

*Next: [Feedback Loop Documentation →](04_feedback_loop.md)*
