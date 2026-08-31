"""
generate/narrative_generator.py

Generates realistic LLM-written fraud narratives for the unstructured layer.

For attacks involving social engineering (phishing emails, dispute text,
mule recruitment scripts, vishing call scripts), this module asks Gemini
to produce high-fidelity text samples that complete the multi-modal
fraud dataset -- giving the classifier text-based signals alongside
structured transaction features.

Generated narratives are stored in the fraud_narrative column of
the synthetic dataset.

Usage:
    from generate.narrative_generator import NarrativeGenerator
    gen = NarrativeGenerator()
    narrative = gen.generate_for_attack(attack_dict, transaction_dict)
    batch_df = gen.generate_batch(fraud_df, max_per_attack=20)
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from utils.llm_client import get_llm

log = logging.getLogger("narrative_generator")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

TAXONOMY_PATH = PROJECT_ROOT / "identify" / "taxonomy.json"

# -- Narrative type classifier -------------------------------------------------

NARRATIVE_TYPE_PROMPT = """
For each of these payment fraud attack types, classify what kind of 
unstructured text narrative this attack would generate in the real world.

For each attack, return the narrative_type from:
- "phishing_email"       : Attacker sends phishing email to victim
- "vishing_script"       : Attacker phone call script  
- "dispute_narrative"    : Fraudulent chargeback/dispute text written to bank
- "mule_recruitment"     : Job ad or message recruiting money mules
- "fake_invoice"         : Fraudulent B2B invoice text
- "social_engineering"   : WhatsApp/SMS social engineering message
- "deepfake_briefing"    : Context for a deepfake video scenario
- "transaction_note"     : Suspicious payment reference/note field
- "none"                 : Attack is purely numeric, no text component

Return ONLY this JSON:
{
  "classifications": [
    {
      "attack_id": "ATK-001",
      "narrative_type": "phishing_email",
      "context": "Brief (1 sentence) description of what the narrative represents"
    }
  ]
}

Attacks:
{attacks_json}
"""

# -- Per-narrative-type prompts -------------------------------------------------

NARRATIVE_PROMPTS: dict[str, str] = {

"phishing_email": """
Generate a realistic, highly personalized spear-phishing email for this fraud scenario.
The email must look legitimate and be contextually specific -- not generic spam.

Attack context: {attack_name}
Transaction amount: {amount} {currency}
Sender profile: Account age {account_age} days, channel: {channel}
Attack details: {attack_description}

Write a complete phishing email (subject line + body) that would realistically
accompany this fraudulent transaction. Make it specific, convincing, and contextually
appropriate for a {channel} payment channel. Include urgency triggers.

Return ONLY a JSON object:
{{"subject": "Email subject line", "body": "Full email body text"}}
""",

"vishing_script": """
Generate a realistic vishing (voice phishing) call script for this fraud scenario.
This is for DEFENSIVE research -- understanding attack scripts helps fraud teams train staff.

Attack context: {attack_name}
Transaction amount: {amount} {currency}  
Channel: {channel}
Attack details: {attack_description}

Write a natural-sounding call script an attacker would use. Include:
- Opening (who attacker claims to be)
- The false urgency or story
- The social engineering hook
- The specific ask (OTP, transfer authorization, etc.)

Return ONLY a JSON object:
{{"opener": "How call starts", "script": "Full dialogue script", "hook": "The key manipulation"}}
""",

"dispute_narrative": """
Generate a realistic fraudulent chargeback dispute narrative.
This is for DEFENSIVE research -- training dispute review teams to spot fabricated claims.

Attack context: {attack_name}
Transaction amount: {amount} {currency}
Merchant category: {merchant_category}
Attack details: {attack_description}

Write a convincing first-person dispute claim that:
- Uses the correct chargeback reason code framing
- Is specific with dates, amounts, merchant names
- Sounds like a frustrated-but-reasonable customer
- Is designed to maximize chargeback approval probability

Return ONLY a JSON object:
{{"reason_code": "Dispute reason", "narrative": "Full dispute text", "supporting_claims": ["claim1", "claim2"]}}
""",

"mule_recruitment": """
Generate a realistic money mule recruitment message for this fraud scenario.
For DEFENSIVE research -- helping compliance teams identify mule recruitment patterns.

Attack context: {attack_name}
Channel: {channel}
Attack details: {attack_description}

Write a recruitment post/message that would appear on job boards, WhatsApp, or Telegram.
It must sound like a legitimate job opportunity to naive victims.

Return ONLY a JSON object:
{{"platform": "Where this would be posted", "message": "Full recruitment text", "red_flags": ["flag1", "flag2"]}}
""",

"social_engineering": """
Generate a realistic SMS/WhatsApp social engineering message for this fraud scenario.
For DEFENSIVE research.

Attack context: {attack_name}
Transaction amount: {amount} {currency}
Channel: {channel}
Attack details: {attack_description}

Write a short, urgent message an attacker sends to a victim to trigger a fraudulent payment.
Use realistic urgency, authority, or fear triggers. Include sender spoofing context.

Return ONLY a JSON object:
{{"spoofed_sender": "Who the message appears to be from", "message": "Full text message", "urgency_trigger": "The psychological hook used"}}
""",

"fake_invoice": """
Generate a realistic fraudulent B2B invoice narrative for this fraud scenario.
For DEFENSIVE research.

Attack context: {attack_name}
Amount: {amount} {currency}
Attack details: {attack_description}

Write the key text elements of a fraudulent invoice designed to trigger payment:
- Company name and registration details (plausible but fake)
- Service description
- Payment instructions (with diverted bank details)

Return ONLY a JSON object:
{{"vendor_name": "Fake company name", "service_description": "What's supposedly being invoiced", "payment_note": "Instructions including fraudulent bank details", "urgency": "Payment deadline pressure applied"}}
""",

"transaction_note": """
Generate a realistic fraudulent payment reference/note for this transaction.
For DEFENSIVE research -- these appear in the transaction memo/reference field.

Attack context: {attack_name}
Amount: {amount} {currency}
Channel: {channel}

Write a plausible payment reference that would not raise suspicion in manual review
but relates to this fraudulent transaction type.

Return ONLY a JSON object:
{{"reference": "Payment reference text", "merchant_display": "How merchant name appears", "notes": "Additional context"}}
""",

}

DEFAULT_NARRATIVE = {
    "type": "none",
    "content": None,
    "summary": "Numeric/behavioral attack -- no text narrative",
}


class NarrativeGenerator:
    """
    Generates LLM-written fraud narratives for social engineering attacks.
    Caches Gemini's narrative type classifications to minimize API calls.
    """

    def __init__(self, taxonomy_path: Path = TAXONOMY_PATH):
        self.llm = get_llm()
        self._narrative_types: dict[str, dict] = {}  # attack_id -> type info

        with open(taxonomy_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.attacks = {a["id"]: a for a in data.get("attacks", [])}

    def _classify_narrative_types(self, attack_ids: list[str]) -> None:
        """
        Ask Gemini to classify narrative type for each attack (one batch call).
        Populates self._narrative_types cache.
        """
        uncached = [aid for aid in attack_ids if aid not in self._narrative_types]
        if not uncached:
            return

        attacks_to_classify = [self.attacks[aid] for aid in uncached if aid in self.attacks]
        if not attacks_to_classify:
            return

        # Batch in groups of 15
        batch_size = 15
        for i in range(0, len(attacks_to_classify), batch_size):
            batch = attacks_to_classify[i : i + batch_size]
            prompt = NARRATIVE_TYPE_PROMPT.format(
                attacks_json=json.dumps(
                    [{"id": a["id"], "name": a["name"],
                      "category": a["category"],
                      "genai_technique": a.get("genai_technique", ""),
                      "control_bypassed": a.get("control_bypassed", "")}
                     for a in batch],
                    indent=2
                )
            )
            try:
                data = self.llm.generate_json(prompt, temperature=0.1)
                for item in data.get("classifications", []):
                    self._narrative_types[item["attack_id"]] = item
            except Exception as exc:
                log.warning(f"Narrative type classification failed: {exc}")
                for atk in batch:
                    self._narrative_types[atk["id"]] = {
                        "attack_id": atk["id"],
                        "narrative_type": "none",
                        "context": "",
                    }
            time.sleep(1.0)

    def generate_for_attack(
        self,
        attack_id: str,
        amount: float,
        channel: str,
        merchant_category: str,
        account_age_days: int,
        currency: str = "INR",
    ) -> dict[str, Any]:
        """
        Generate a single fraud narrative for one attack + transaction combo.

        Returns:
            {"type": str, "content": dict, "summary": str}
        """
        # Ensure type is classified
        self._classify_narrative_types([attack_id])

        type_info = self._narrative_types.get(attack_id, {})
        narrative_type = type_info.get("narrative_type", "none")

        if narrative_type == "none" or narrative_type not in NARRATIVE_PROMPTS:
            return DEFAULT_NARRATIVE

        attack = self.attacks.get(attack_id, {})
        prompt_template = NARRATIVE_PROMPTS[narrative_type]

        prompt = prompt_template.format(
            attack_name=attack.get("name", "Unknown"),
            attack_description=attack.get("evasion_characteristics", ""),
            amount=f"{amount:,.2f}",
            currency=currency,
            channel=channel,
            merchant_category=merchant_category,
            account_age=account_age_days,
        )

        try:
            content = self.llm.generate_json(prompt, temperature=0.85)
            # Build a plain-text summary for the DataFrame column
            summary = self._build_summary(narrative_type, content)
            return {
                "type": narrative_type,
                "content": content,
                "summary": summary,
            }
        except Exception as exc:
            log.debug(f"Narrative gen failed for {attack_id}: {exc}")
            return DEFAULT_NARRATIVE

    def _build_summary(self, narrative_type: str, content: dict) -> str:
        """Extract a single readable string from narrative content."""
        if narrative_type == "phishing_email":
            return f"[PHISHING] {content.get('subject', '')} | {str(content.get('body',''))[:100]}"
        elif narrative_type == "vishing_script":
            return f"[VISHING] {content.get('opener', '')} | Hook: {content.get('hook','')}"
        elif narrative_type == "dispute_narrative":
            return f"[DISPUTE] {content.get('reason_code', '')} | {str(content.get('narrative',''))[:100]}"
        elif narrative_type == "mule_recruitment":
            return f"[MULE] {content.get('platform','')} | {str(content.get('message',''))[:100]}"
        elif narrative_type == "social_engineering":
            return f"[SMS] From: {content.get('spoofed_sender','')} | {str(content.get('message',''))[:100]}"
        elif narrative_type == "fake_invoice":
            return f"[INVOICE] {content.get('vendor_name','')} | {content.get('service_description','')[:80]}"
        elif narrative_type == "transaction_note":
            return f"[NOTE] {content.get('reference','')}"
        return str(content)[:150]

    def generate_batch(
        self,
        fraud_df: pd.DataFrame,
        max_per_attack: int = 20,
        rate_limit_delay: float = 0.5,
    ) -> pd.DataFrame:
        """
        Generate narratives for a subset of fraud transactions.
        Adds 'fraud_narrative_type' and 'fraud_narrative' columns to fraud_df.

        Args:
            fraud_df: DataFrame with is_fraud=1 rows
            max_per_attack: Max narratives to generate per attack type (API cost control)
            rate_limit_delay: Seconds between LLM calls

        Returns:
            fraud_df with narrative columns added
        """
        if "attack_id" not in fraud_df.columns:
            log.warning("No attack_id column -- skipping narrative generation")
            fraud_df["fraud_narrative_type"] = "none"
            fraud_df["fraud_narrative"] = None
            return fraud_df

        all_attack_ids = fraud_df["attack_id"].unique().tolist()
        log.info(f"Classifying narrative types for {len(all_attack_ids)} attack types...")
        self._classify_narrative_types(all_attack_ids)

        # Initialize columns
        fraud_df = fraud_df.copy()
        fraud_df["fraud_narrative_type"] = "none"
        fraud_df["fraud_narrative"] = None

        generated_count = 0
        for attack_id in all_attack_ids:
            attack_rows = fraud_df[fraud_df["attack_id"] == attack_id]
            # Sample up to max_per_attack
            sample = attack_rows.head(max_per_attack)

            type_info = self._narrative_types.get(attack_id, {})
            narrative_type = type_info.get("narrative_type", "none")

            if narrative_type == "none":
                continue

            log.info(f"  Generating {len(sample)} '{narrative_type}' narratives for {attack_id}")

            for idx, row in sample.iterrows():
                narrative = self.generate_for_attack(
                    attack_id=attack_id,
                    amount=float(row.get("amount", 0)),
                    channel=str(row.get("channel", "card_not_present")),
                    merchant_category=str(row.get("merchant_category", "retail")),
                    account_age_days=int(row.get("sender_age_days", 90)),
                )
                fraud_df.at[idx, "fraud_narrative_type"] = narrative["type"]
                fraud_df.at[idx, "fraud_narrative"] = narrative["summary"]
                generated_count += 1
                time.sleep(rate_limit_delay)

        log.info(f"Narratives generated: {generated_count} rows")
        return fraud_df
