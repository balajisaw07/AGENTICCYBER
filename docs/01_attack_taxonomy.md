# Attack Taxonomy Documentation

## Overview

This document catalogs **40 distinct GenAI-powered payment fraud attack vectors**, organized by channel and technique. Each entry follows a MITRE ATT&CK-inspired schema for structured, machine-readable output that directly drives the generation engine.

> **Note**: This taxonomy is also available as `identify/taxonomy.json` — the structured version is what the code consumes. This document provides the human-readable rationale and real-world grounding for each vector.

---

## Taxonomy Schema

Each attack entry contains:
```json
{
  "id": "ATK-001",
  "name": "Human-readable attack name",
  "category": "Attack category",
  "channel": "Payment channel targeted",
  "genai_technique": "What GenAI capability enables this",
  "control_bypassed": "What fraud control this defeats",
  "behavioral_signature": {
    "amount_pattern": "...",
    "velocity_pattern": "...",
    "timing_pattern": "...",
    "geo_pattern": "..."
  },
  "real_world_grounding": "Reference to known fraud typology",
  "detection_difficulty": "Low / Medium / High / Very High",
  "evasion_characteristics": "Why this is hard to detect"
}
```

---

## Category 1: Synthetic Identity Fraud

### ATK-001 — AI-Generated Synthetic Identity for Account Opening
**Channel**: Card / Bank Account  
**GenAI Technique**: LLM-generated biographical data + GAN-generated face photos  
**Control Bypassed**: KYC identity verification  
**Behavioral Signature**:
- Low-value transactions for first 30–60 days (credit building)
- Sudden high-value bust-out after credit limit increase
- No prior financial history
- Device fingerprint shows VPN usage  
**Real-World Grounding**: Synthetic identity fraud cost US banks $6B in 2023 (FRB report). GenAI accelerates ID document generation and makes synthetic faces pass liveness checks.  
**Detection Difficulty**: High  
**Evasion**: Behavior mimics legitimate credit-building customers exactly

---

### ATK-002 — GAN-Generated KYC Document Forgery
**Channel**: Digital Wallet / BNPL  
**GenAI Technique**: GAN/Diffusion model generating photorealistic ID documents  
**Control Bypassed**: Document authenticity check, OCR verification  
**Behavioral Signature**:
- Rapid account funding after verification
- Immediate high-value withdrawal or purchase
- Single use — account abandoned after fraud  
**Real-World Grounding**: Deepfake ID documents have been detected by Onfido, Jumio, and others since 2023.  
**Detection Difficulty**: High  
**Evasion**: Document metadata is AI-generated to match expected patterns

---

### ATK-003 — LLM-Fabricated Credit History Narrative
**Channel**: BNPL / Lending  
**GenAI Technique**: LLM generates plausible employment history, bank statement narratives  
**Control Bypassed**: Manual underwriting review, soft credit checks  
**Behavioral Signature**:
- Loan application followed by immediate default
- Employment info unverifiable (SME/freelance framing)  
**Real-World Grounding**: Mortgage fraud using AI-generated pay stubs reported in 2024 by CFPB.  
**Detection Difficulty**: Medium  
**Evasion**: Narratives are grammatically perfect and contextually consistent

---

## Category 2: Account Takeover (ATO)

### ATK-004 — Voice-Cloned OTP Social Engineering
**Channel**: UPI / Mobile Banking  
**GenAI Technique**: Voice cloning (ElevenLabs-class models) to impersonate bank agents  
**Control Bypassed**: OTP-based 2FA, voice verification  
**Behavioral Signature**:
- OTP validated from different location than usual
- Large transfer immediately following OTP validation
- New beneficiary added + immediately transacted  
**Real-World Grounding**: FTC reports voice cloning scam losses exceeded $2.6B in 2023. Multiple Indian UPI voice clone cases reported by RBI.  
**Detection Difficulty**: High  
**Evasion**: Customer is the one who inputs the OTP — no system compromise needed

---

### ATK-005 — Deepfake Video Liveness Check Bypass
**Channel**: Card / Bank Account / Wallet  
**GenAI Technique**: Real-time deepfake video generation using victim's social media photos  
**Control Bypassed**: Video liveness verification for ATO or new device enrollment  
**Behavioral Signature**:
- New device enrollment followed by password reset
- Location change to high-risk geography
- Immediate large transfer to new payee  
**Real-World Grounding**: Deepfake liveness bypass demonstrated against several major KYC vendors in 2024.  
**Detection Difficulty**: Very High  
**Evasion**: Defeats the explicit anti-fraud control (liveness check)

---

### ATK-006 — LLM-Personalized Spear-Phishing for Credential Harvest
**Channel**: Card / Bank Account  
**GenAI Technique**: LLM generates hyper-personalized phishing emails using OSINT from LinkedIn/social media  
**Control Bypassed**: Spam filters, user skepticism  
**Behavioral Signature**:
- Login from new IP/device
- Rapid credential change post-login
- Immediate fund movement  
**Real-World Grounding**: 2024 Verizon DBIR shows phishing remains #1 initial access vector; LLM-personalized phishing shows 3-4x higher click rates.  
**Detection Difficulty**: Medium  
**Evasion**: Emails contain no generic indicators — specific to victim's employer, colleagues, recent events

---

### ATK-007 — AI-Optimized Password Spray Attack
**Channel**: Online Banking / Wallet  
**GenAI Technique**: LLM generates likely passwords based on victim's personal data, then optimizes spray order  
**Control Bypassed**: Account lockout (by staying under threshold per account)  
**Behavioral Signature**:
- Multiple failed logins spread across many accounts at low velocity
- Login succeeds with exact threshold spacing  
**Real-World Grounding**: Classic credential stuffing, now AI-optimized to evade lockout rules.  
**Detection Difficulty**: Medium  
**Evasion**: Low velocity per account; looks like user forgetting password

---

## Category 3: Card Fraud

### ATK-008 — AI-Optimized Card Testing (BIN Attack)
**Channel**: Card  
**GenAI Technique**: ML model learns which micro-transactions are least likely to be flagged; RL agent optimizes testing sequence  
**Control Bypassed**: Velocity rules, card testing detection  
**Behavioral Signature**:
- Small transactions ($0.01–$2) across merchants unlikely to trigger alerts
- Burst of testing followed by large fraudulent charge
- Timing adapted to look like "forgot card was saved" behavior  
**Real-World Grounding**: BIN attacks are the #1 card fraud type by volume. AI-optimization is the emerging variant.  
**Detection Difficulty**: High  
**Evasion**: Testing behavior is indistinguishable from legitimate micropayments

---

### ATK-009 — GAN-Generated Card Number Prediction
**Channel**: Card (Card-Not-Present)  
**GenAI Technique**: GAN trained on card number structure to predict valid numbers for confirmed BINs  
**Control Bypassed**: Random card number enumeration protection  
**Behavioral Signature**:
- High volume of CNP attempts across merchants
- Sequential-ish but not purely sequential card numbers  
**Real-World Grounding**: Luhn-aware card generation has existed for years; GAN-based approaches reduce enumeration attempts needed.  
**Detection Difficulty**: Medium  
**Evasion**: GAN-generated numbers cluster around valid patterns, reducing noise

---

### ATK-010 — Adversarial Perturbation of Transaction Features
**Channel**: Card / UPI  
**GenAI Technique**: Adversarial ML: perturb transaction features (amount, merchant, time) to cross the classifier's decision boundary  
**Control Bypassed**: ML-based fraud detector  
**Behavioral Signature**:
- Transactions adjusted to round numbers with "normal" looking merchant categories
- Time-of-day shifted to low-risk window
- Amount split to stay below threshold  
**Real-World Grounding**: Adversarial examples against tabular ML models are well-documented in academic literature (Cartella et al., 2021).  
**Detection Difficulty**: Very High  
**Evasion**: Explicitly targets the classifier's learned decision boundary

---

## Category 4: Social Engineering & Mule Networks

### ATK-011 — LLM-Orchestrated Money Mule Recruitment
**Channel**: P2P / Bank Transfer  
**GenAI Technique**: LLM generates personalized recruitment messages at scale, maintains convincing conversation over weeks  
**Control Bypassed**: Human review of suspicious outbound transfers  
**Behavioral Signature**:
- New beneficiary onboarding followed by regular inbound-then-outbound pattern
- Mule account shows unusual same-day fund forwarding  
**Real-World Grounding**: INTERPOL's 2023 financial crime report highlights AI-assisted mule recruitment. UK Finance reports mule networks growing 30% YoY.  
**Detection Difficulty**: High  
**Evasion**: Each mule's behavior looks individually legitimate

---

### ATK-012 — AI-Generated Fake Customer Service Impersonation
**Channel**: All Channels  
**GenAI Technique**: LLM + voice clone creates a convincing fake bank customer service line  
**Control Bypassed**: Customer trust in their bank  
**Behavioral Signature**:
- Authorized push payment (APP fraud) — customer initiates the transfer voluntarily
- Transfer to account described as "holding account" or "secure account"
- Single large transaction  
**Real-World Grounding**: UK APP fraud caused £460M loss in 2023 (PSR report). AI-voice bank impersonation is rapidly emerging.  
**Detection Difficulty**: Very High  
**Evasion**: Customer authorizes the payment — no unauthorized access needed

---

### ATK-013 — Deepfake CEO/CFO Fraud (BEC)
**Channel**: Wire Transfer / Corporate Banking  
**GenAI Technique**: Deepfake video of CEO instructing finance team to wire funds  
**Control Bypassed**: Verbal authorization requirement for large wire transfers  
**Behavioral Signature**:
- Unusual international wire to new beneficiary
- Request outside normal business hours
- Bypasses dual-approval by claiming urgency  
**Real-World Grounding**: $25M deepfake CFO fraud case at Hong Kong firm (2024). FBI IC3 reports BEC losses of $2.9B.  
**Detection Difficulty**: Very High  
**Evasion**: Targets the human-in-the-loop authorization control explicitly

---

### ATK-014 — LLM-Written Fake Investment Platform Scam
**Channel**: Bank Transfer / P2P  
**GenAI Technique**: LLM generates entire fake investment platform (website copy, support chat, performance reports)  
**Control Bypassed**: Customer skepticism (looks legitimate), outbound payment controls  
**Behavioral Signature**:
- Regular small investments over weeks, then large "top-up"
- Outbound wire to offshore accounts  
**Real-World Grounding**: "Pig butchering" scam variant; FBI reports $3.3B losses in 2023.  
**Detection Difficulty**: High  
**Evasion**: Customer voluntarily makes payments over extended period

---

## Category 5: Chargeback & Dispute Fraud

### ATK-015 — LLM-Generated Fake Dispute Narratives
**Channel**: Card (Chargeback)  
**GenAI Technique**: LLM generates compelling, specific dispute narratives that perfectly match dispute eligibility criteria  
**Control Bypassed**: Manual dispute review  
**Behavioral Signature**:
- High dispute volume from single account or cohort
- All disputes result in chargeback (unusually high win rate)
- Disputes submitted at optimal timing  
**Real-World Grounding**: Chargeback fraud ("friendly fraud") costs merchants $117B annually. LLM-generated narratives are the next evolution.  
**Detection Difficulty**: Medium  
**Evasion**: Narratives are individually convincing; pattern only visible at cohort level

---

### ATK-016 — AI-Coordinated Refund Abuse
**Channel**: E-commerce / Card  
**GenAI Technique**: LLM orchestrates coordinated refund claims across multiple accounts  
**Control Bypassed**: Per-account refund limits  
**Behavioral Signature**:
- Multiple accounts with near-identical purchase→return patterns
- Returns claimed without actual item return  
**Real-World Grounding**: Organized retail crime rings increasingly use automation for return fraud.  
**Detection Difficulty**: Medium  
**Evasion**: Spread across many accounts; each individually below threshold

---

## Category 6: Prompt Injection & AI System Attacks

### ATK-017 — Prompt Injection Against AI Fraud Review System
**Channel**: All Channels  
**GenAI Technique**: Adversarial text embedded in transaction metadata to manipulate LLM-based fraud review  
**Control Bypassed**: AI-powered fraud review layer  
**Behavioral Signature**:
- Unusual characters or text in transaction description/notes field
- High-risk transaction with LLM explanation rating it as low-risk  
**Real-World Grounding**: Prompt injection attacks against LLM-integrated systems documented by OWASP LLM Top 10.  
**Detection Difficulty**: Very High  
**Evasion**: Attacks the AI system itself, not the rules

---

### ATK-018 — Data Poisoning Attack on Fraud Model Training
**Channel**: All Channels  
**GenAI Technique**: Adversarial ML: inject carefully crafted "benign" samples into training pipeline to degrade model accuracy on specific attack types  
**Control Bypassed**: The fraud detection model itself  
**Behavioral Signature**:
- Gradual degradation of detection accuracy for specific transaction types
- False negative rate increases for targeted attack category  
**Real-World Grounding**: Data poisoning attacks on ML systems are an active research area; increasingly relevant as banks use customer data for model updates.  
**Detection Difficulty**: Very High  
**Evasion**: Attack is distributed over many transactions over time; individual samples look clean

---

## Category 7: Digital Wallet & UPI Fraud

### ATK-019 — AI-Generated QR Code Fraud
**Channel**: UPI / Digital Wallet  
**GenAI Technique**: LLM generates convincing payment request with spoofed merchant name  
**Control Bypassed**: Customer verification of payment destination  
**Behavioral Signature**:
- Payment to unknown UPI ID formatted to look like known merchant
- Single transaction; customer doesn't realize until later  
**Real-World Grounding**: QR code fraud is India's fastest-growing fraud type per NPCI 2024 report.  
**Detection Difficulty**: Low  
**Evasion**: Looks like a normal merchant payment

---

### ATK-020 — AI-Optimized Wallet Draining via Linked Accounts
**Channel**: Digital Wallet  
**GenAI Technique**: RL agent identifies optimal drain sequence across linked accounts to maximize extracted value before detection  
**Control Bypassed**: Velocity limits, linked account rules  
**Behavioral Signature**:
- Sequential transfers across linked accounts at optimal intervals
- Final transfer to external unlinked account  
**Real-World Grounding**: Linked account exploitation is a known attack vector; AI optimization is the emerging variant.  
**Detection Difficulty**: High  
**Evasion**: Each transfer individually within normal limits

---

## Category 8: BNPL & Lending Fraud

### ATK-021 — AI-Fabricated Income Verification
**Channel**: BNPL / Personal Loan  
**GenAI Technique**: LLM + image generation creates fake bank statements, salary slips, tax returns  
**Control Bypassed**: Income verification for credit decisioning  
**Behavioral Signature**:
- Loan fully drawn immediately after approval
- No repayments made; account defaults  
**Real-World Grounding**: Fake document fraud in lending has exploded; AI makes forgeries harder to detect.  
**Detection Difficulty**: Medium  
**Evasion**: Documents pass OCR and visual inspection; inconsistencies only visible on deep forensic review

---

### ATK-022 — BNPL Account Farm for Goods Resale
**Channel**: BNPL  
**GenAI Technique**: LLM manages multiple synthetic identity accounts at scale; automates checkout process  
**Control Bypassed**: Per-account BNPL limits  
**Behavioral Signature**:
- Multiple accounts purchasing same high-value goods (electronics, luxury)
- Delivery to same address or address cluster
- All accounts default simultaneously  
**Real-World Grounding**: Organized BNPL fraud rings identified by Klarna and Afterpay in 2023.  
**Detection Difficulty**: High  
**Evasion**: Addresses and devices vary; synthetic IDs look unique

---

## Category 9: Cross-Channel & Emerging Attacks

### ATK-023 — Cross-Channel Coordinated Attack (Card + UPI + Wallet)
**Channel**: Multi-channel  
**GenAI Technique**: LLM orchestrates simultaneous attacks across channels to overwhelm fraud review capacity  
**Control Bypassed**: Per-channel velocity limits; analyst bandwidth  
**Behavioral Signature**:
- Simultaneous unusual activity across all payment channels
- Total value spread across channels to avoid per-channel limits  
**Real-World Grounding**: Coordinated multi-channel fraud is flagged as emerging by SWIFT and FIS.  
**Detection Difficulty**: Very High  
**Evasion**: Each channel's activity is below threshold; cross-channel view required

---

### ATK-024 — AI-Personalized Vishing at Scale
**Channel**: All Channels  
**GenAI Technique**: LLM + voice clone generates personalized phone scripts; automated call system runs 1000s of calls simultaneously  
**Control Bypassed**: Customer skepticism through personalization  
**Behavioral Signature**:
- Authorization of large transfer following phone call
- Transfer to account described as "fraud investigation holding account"  
**Real-World Grounding**: Automated vishing campaigns documented by Hiya and Truecaller in 2024.  
**Detection Difficulty**: High  
**Evasion**: Customer self-authorizes the transfer

---

### ATK-025 — Generative AI-Powered Insider Threat Simulation
**Channel**: All Channels (backend)  
**GenAI Technique**: LLM generates plausible insider trade patterns that mimic legitimate employee access behavior  
**Control Bypassed**: Insider threat detection, UEBA systems  
**Behavioral Signature**:
- Access patterns match typical employee behavior
- Data exfiltration disguised as routine report generation  
**Real-World Grounding**: Insider threat costs average $15.4M per incident per Ponemon 2023.  
**Detection Difficulty**: Very High  
**Evasion**: Mimics legitimate behavior patterns of real employees

---

## Additional Attack Vectors (ATK-026 through ATK-040)

| ID | Name | Channel | GenAI Technique | Difficulty |
|----|------|---------|-----------------|------------|
| ATK-026 | AI-Generated Fake Escrow Platform | Wire Transfer | LLM website generation | High |
| ATK-027 | Deepfake Mortgage Application Video | Mortgage | Deepfake identity verification | Very High |
| ATK-028 | LLM Romance Scam at Scale | P2P Transfer | LLM maintains relationships with 100s of victims simultaneously | High |
| ATK-029 | AI-Optimized Carding Forum Strategy | Card (CNP) | RL agent learns optimal carding methodology | High |
| ATK-030 | Fake Merchant Onboarding via AI | Card Acquiring | LLM generates fake business documentation | Medium |
| ATK-031 | AI-Generated Fake Invoices (B2B) | Corporate Banking | LLM + image gen creates convincing invoices | Medium |
| ATK-032 | Voice Clone Customer Service Bypass | All Channels | Voice clone defeats voice biometric authentication | Very High |
| ATK-033 | LLM-Assisted Money Laundering Layering | Wire/Crypto | LLM plans transaction graph to defeat AML rules | Very High |
| ATK-034 | AI Tax Refund Fraud | ACH/Direct Deposit | LLM generates convincing fraudulent returns | Medium |
| ATK-035 | Deepfake Notarized Document | Real Estate/Wire | Deepfake video of notarization | High |
| ATK-036 | AI-Generated Fake Reviews for Merchant Fraud | Card Acquiring | LLM generates fake merchant reviews/legitimacy signals | Low |
| ATK-037 | Generative AI Crypto Rug Pull | Crypto-linked | LLM generates fake whitepapers and community engagement | Medium |
| ATK-038 | AI-Optimized Structuring (Smurfing) | Cash/Wire | RL agent optimizes transaction sizes to avoid CTR thresholds | High |
| ATK-039 | Synthetic Voice Clone for Automated IVR Bypass | Phone Banking | Voice clone defeats IVR voice authentication | High |
| ATK-040 | LLM-Powered Phishing Kit Generation | All Channels | LLM generates novel phishing kits that evade email filters | Medium |

---

## Attack Distribution Summary

| Category | Count | Detection Difficulty Distribution |
|----------|-------|-----------------------------------|
| Synthetic Identity | 3 | 2 High, 1 Medium |
| Account Takeover | 4 | 2 Very High, 1 High, 1 Medium |
| Card Fraud | 3 | 2 High, 1 Medium |
| Social Engineering / Mule | 4 | 3 Very High, 1 High |
| Chargeback & Dispute | 2 | 1 Medium, 1 Medium |
| AI System Attacks | 2 | 2 Very High |
| Wallet & UPI | 2 | 1 High, 1 Low |
| BNPL & Lending | 2 | 1 Medium, 1 High |
| Cross-Channel & Emerging | 3 | 2 High, 1 Very High |
| Additional Vectors | 15 | Mix |
| **TOTAL** | **40** | |

---

## Channels Covered

- ✅ Card (Credit/Debit, CNP, Card-Present)
- ✅ UPI (Unified Payments Interface)
- ✅ Digital Wallets (PayTM, PhonePe, etc.)
- ✅ BNPL (Buy Now Pay Later)
- ✅ P2P Transfers
- ✅ Wire Transfers (Domestic & International)
- ✅ ACH / Direct Deposit
- ✅ Corporate Banking / B2B
- ✅ Mobile Banking
- ✅ Phone Banking (IVR)

---

*Next: [Generation Engine Documentation →](02_generation_engine.md)*
