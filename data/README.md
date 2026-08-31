# PaySim Dataset — Download Instructions

The system works without PaySim (it auto-generates a Gemini-powered synthetic base).
But for best data quality, download PaySim from Kaggle:

## Quick Download (5 minutes)

### Option A — Kaggle Web UI
1. Go to https://www.kaggle.com/datasets/ealaxi/paysim1
2. Sign in or create a free Kaggle account
3. Click **Download** → downloads `archive.zip`
4. Extract → rename the CSV to `paysim.csv`
5. Place it at: `data/raw/paysim.csv`

### Option B — Kaggle API (faster, no browser)
```bash
# Install Kaggle CLI
pip install kaggle

# Set up API key
# 1. Go to https://www.kaggle.com/settings/account
# 2. Scroll to API section → click "Create New Token"
# 3. Downloads kaggle.json → place at C:\Users\<you>\.kaggle\kaggle.json

# Download dataset
kaggle datasets download -d ealaxi/paysim1 -p data/raw/ --unzip

# Rename the file
# PS_20174392719_1491204439457_log.csv → paysim.csv
Move-Item "data/raw/PS_20174392719_1491204439457_log.csv" "data/raw/paysim.csv"
```

## What PaySim Contains
- ~6.3 million transactions
- 11 columns: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
  nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
- Simulates 30 days of mobile money transactions
- ~8,213 fraud cases (0.13% fraud rate)

## Without PaySim
The system automatically falls back to a Gemini-generated synthetic base:
- Gemini generates realistic statistical distributions for Indian APAC payments
- Creates log-normal amount distributions, channel weights, time patterns
- Statistically rigorous but based on LLM knowledge, not real transactions
- For hackathon purposes this is perfectly valid

## File Size
- PaySim CSV: ~490 MB
- Cached parquet (after first run): ~60 MB (fast reload)
