"""
identify/taxonomy_critique.py

Standalone critique, deduplication, and enrichment pass
for an existing taxonomy.json.

Can be run independently to improve a generated taxonomy,
or called from taxonomy_generator.py's internal critique step.

Usage:
    python identify/taxonomy_critique.py
    python identify/taxonomy_critique.py --threshold 6.5 --similarity 0.65
"""

import json
import logging
import sys
import os
import argparse
import time
from pathlib import Path
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from utils.llm_client import get_llm

log = logging.getLogger("taxonomy_critique")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    datefmt="%H:%M:%S",
)

TAXONOMY_PATH = PROJECT_ROOT / "identify" / "taxonomy.json"


# -- Semantic similarity (geometric -- no LLM needed) ---------------------------

def jaccard(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def word_set(text: str) -> set:
    return set(text.lower().split())


def attack_similarity(a: dict, b: dict) -> float:
    """
    Compute similarity score between two attacks.
    Weights: name (40%) + technique (35%) + channels (25%)
    """
    name_sim = jaccard(word_set(a.get("name", "")), word_set(b.get("name", "")))
    tech_sim  = jaccard(word_set(a.get("genai_technique", "")), word_set(b.get("genai_technique", "")))
    ch_sim    = jaccard(set(a.get("channels", [])), set(b.get("channels", [])))
    return round(0.40 * name_sim + 0.35 * tech_sim + 0.25 * ch_sim, 4)


def find_near_duplicates(attacks: list[dict], threshold: float = 0.70) -> list[tuple]:
    """
    Return (id_a, id_b, similarity) pairs above threshold, sorted descending.
    """
    pairs = []
    for a, b in combinations(attacks, 2):
        sim = attack_similarity(a, b)
        if sim >= threshold:
            pairs.append((a["id"], b["id"], sim))
    return sorted(pairs, key=lambda x: -x[2])


# -- LLM critique prompts -------------------------------------------------------

QUALITY_SCORE_PROMPT = """
You are a senior payment fraud detection expert reviewing attack vectors for a
defensive security research taxonomy.

Score each attack on these dimensions (all 1-10):
- realism: Is this feasible given real payment infrastructure?
- genai_novelty: Does GenAI meaningfully enable this (not just old fraud rebranded)?
- specificity: Are injection_params concrete enough to implement a data generator?
- coverage: Does it cover a meaningfully distinct fraud scenario?
- grounding: Is real_world_grounding specific and credible?

Overall = average of all 5 dimensions.
Flag for removal if overall < {threshold} OR it's a duplicate.

Return ONLY this JSON:
{{
  "scores": [
    {{
      "id": "ATK-001",
      "realism": 8,
      "genai_novelty": 9,
      "specificity": 7,
      "coverage": 8,
      "grounding": 7,
      "overall": 7.8,
      "remove": false,
      "removal_reason": null,
      "improvement_note": "Optional: what would make this better"
    }}
  ]
}}

Attacks to score:
{attacks_json}
"""

DEDUP_RESOLUTION_PROMPT = """
These attack vector pairs have high semantic similarity and may be duplicates.
For each pair, decide which to keep and which to remove.

Keep the one that is:
1. More specific in injection_params
2. More novel in its GenAI usage
3. Better grounded in real-world incidents

Return ONLY this JSON:
{{
  "decisions": [
    {{
      "keep_id": "ATK-001",
      "remove_id": "ATK-002",
      "similarity_score": 0.82,
      "reason": "Why ATK-001 is kept",
      "merge_note": "Any content from ATK-002 to incorporate into ATK-001 (optional)"
    }}
  ]
}}

Duplicate pairs to resolve:
{pairs_json}
"""

ENRICHMENT_PROMPT = """
You are enriching a payment fraud attack vector with additional details.

Current attack:
{attack_json}

Improvement note from quality review:
{improvement_note}

Return an UPDATED version of this attack as JSON, improving:
1. injection_params -- add any missing numeric ranges
2. real_world_grounding -- add more specific references if vague  
3. evasion_characteristics -- be more technically precise

Keep all existing fields. Only improve the specified weaknesses.
Return the complete updated attack object as JSON.
"""


# -- Critique pipeline ----------------------------------------------------------

def score_batch(llm, attacks: list[dict], threshold: float) -> dict[str, dict]:
    """Score a batch of attacks. Returns {id: score_dict}."""
    prompt = QUALITY_SCORE_PROMPT.format(
        threshold=threshold,
        attacks_json=json.dumps(attacks, indent=2),
    )
    try:
        data = llm.generate_json(prompt, temperature=0.1)
        return {s["id"]: s for s in data.get("scores", [])}
    except Exception as exc:
        log.warning(f"Scoring failed: {exc}")
        return {}


def resolve_duplicates(llm, attacks: list[dict], pairs: list[tuple]) -> set[str]:
    """Ask LLM which of each duplicate pair to remove. Returns set of IDs to remove."""
    if not pairs:
        return set()

    attack_map = {a["id"]: a for a in attacks}
    pair_data = []
    for id_a, id_b, sim in pairs:
        if id_a in attack_map and id_b in attack_map:
            pair_data.append({
                "attack_a": attack_map[id_a],
                "attack_b": attack_map[id_b],
                "similarity_score": sim,
            })

    if not pair_data:
        return set()

    prompt = DEDUP_RESOLUTION_PROMPT.format(pairs_json=json.dumps(pair_data, indent=2))
    try:
        data = llm.generate_json(prompt, temperature=0.1)
        return {d["remove_id"] for d in data.get("decisions", [])}
    except Exception as exc:
        log.warning(f"Dedup LLM call failed: {exc}")
        return set()


def enrich_attack(llm, atk: dict, improvement_note: str) -> dict:
    """Ask LLM to improve a specific attack based on critique feedback."""
    prompt = ENRICHMENT_PROMPT.format(
        attack_json=json.dumps(atk, indent=2),
        improvement_note=improvement_note,
    )
    try:
        improved = llm.generate_json(prompt, temperature=0.4)
        if isinstance(improved, dict) and "id" in improved:
            improved["id"] = atk["id"]  # Preserve original ID
            return improved
    except Exception as exc:
        log.warning(f"Enrichment failed for {atk['id']}: {exc}")
    return atk


def generate_quality_report(
    attacks: list[dict],
    scores: dict[str, dict],
    removed_ids: set[str],
) -> None:
    """Write a markdown quality report."""
    report_path = PROJECT_ROOT / "identify" / "taxonomy_quality_report.md"

    lines = [
        "# Taxonomy Quality Report\n\n",
        f"Generated: `{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}`\n\n",
        f"| Stat | Value |\n|---|---|\n",
        f"| Total reviewed | {len(attacks)} |\n",
        f"| Removed | {len(removed_ids)} |\n",
        f"| Final count | {len(attacks) - len(removed_ids)} |\n",
        f"| Avg quality score | "
        f"{sum(s.get('overall', 0) for s in scores.values()) / max(1, len(scores)):.1f} |\n\n",
        "## Attack Scores\n\n",
        "| ID | Name | Realism | GenAI | Specificity | Coverage | Grounding | Overall | Status |\n",
        "|---|---|---|---|---|---|---|---|---|\n",
    ]

    for atk in attacks:
        aid = atk["id"]
        s = scores.get(aid, {})
        status = "X Removed" if aid in removed_ids else "OK Kept"
        lines.append(
            f"| {aid} | {atk['name'][:35]} | "
            f"{s.get('realism','--')} | {s.get('genai_novelty','--')} | "
            f"{s.get('specificity','--')} | {s.get('coverage','--')} | "
            f"{s.get('grounding','--')} | **{s.get('overall','--')}** | {status} |\n"
        )

    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    log.info(f"Quality report -> {report_path}")


# -- Main critique pipeline -----------------------------------------------------

def run_critique(
    taxonomy_path: Path = TAXONOMY_PATH,
    quality_threshold: float = 6.0,
    similarity_threshold: float = 0.70,
    enrich_weak_attacks: bool = True,
    batch_size: int = 8,
) -> None:
    """
    Full critique pipeline:
    1. Load taxonomy
    2. Score all attacks in batches
    3. Find near-duplicates (geometric)
    4. Resolve duplicates with LLM
    5. Remove low-quality entries
    6. Optionally enrich weak-but-kept attacks
    7. Re-save taxonomy + quality report
    """
    log.info("=" * 60)
    log.info("  Taxonomy Critique & Quality Pass")
    log.info("=" * 60)

    with open(taxonomy_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    attacks = data.get("attacks", [])
    categories_meta = data.get("metadata", {}).get("categories", [])
    log.info(f"Loaded {len(attacks)} attacks")

    llm = get_llm()
    all_scores: dict[str, dict] = {}

    # Step 1: Score all attacks
    log.info(f"\nStep 1: Quality scoring (batch_size={batch_size})...")
    for i in range(0, len(attacks), batch_size):
        batch = attacks[i : i + batch_size]
        scores = score_batch(llm, batch, quality_threshold)
        all_scores.update(scores)
        log.info(f"  Scored batch {i//batch_size + 1}/{-(-len(attacks)//batch_size)}")
        time.sleep(2.0)

    # Step 2: Find near-duplicates
    log.info(f"\nStep 2: Duplicate detection (threshold={similarity_threshold})...")
    pairs = find_near_duplicates(attacks, threshold=similarity_threshold)
    log.info(f"  Found {len(pairs)} potential duplicate pairs")
    for id_a, id_b, sim in pairs[:10]:
        a_name = next((a["name"] for a in attacks if a["id"] == id_a), "?")
        b_name = next((a["name"] for a in attacks if a["id"] == id_b), "?")
        log.info(f"    {id_a} ({a_name[:30]}) ↔ {id_b} ({b_name[:30]}) sim={sim:.2f}")

    # Step 3: LLM duplicate resolution
    ids_to_remove: set[str] = set()
    if pairs:
        log.info("\nStep 3: LLM duplicate resolution...")
        ids_to_remove = resolve_duplicates(llm, attacks, pairs)
        log.info(f"  Marked {len(ids_to_remove)} attacks for removal")
        time.sleep(2.0)

    # Step 4: Low-quality removal
    log.info(f"\nStep 4: Quality threshold filter (≥{quality_threshold})...")
    for atk in attacks:
        score = all_scores.get(atk["id"], {})
        overall = score.get("overall")
        if overall is not None and overall < quality_threshold:
            ids_to_remove.add(atk["id"])
            log.info(f"  Low quality: {atk['id']} score={overall:.1f} -- {atk['name'][:40]}")
        if score.get("remove"):
            ids_to_remove.add(atk["id"])
            log.info(f"  Flagged for removal: {atk['id']} -- {score.get('removal_reason','')}")

    # Step 5: Enrich weak-but-kept attacks
    if enrich_weak_attacks:
        log.info("\nStep 5: Enriching weak attacks...")
        for atk in attacks:
            if atk["id"] in ids_to_remove:
                continue
            score = all_scores.get(atk["id"], {})
            note = score.get("improvement_note")
            overall = score.get("overall", 10)
            if note and 6.0 <= overall < 7.5:
                log.info(f"  Enriching {atk['id']} (score={overall:.1f}): {note[:60]}")
                idx = next((i for i, a in enumerate(attacks) if a["id"] == atk["id"]), None)
                if idx is not None:
                    attacks[idx] = enrich_attack(llm, atk, note)
                time.sleep(1.5)

    # Generate report before filtering (shows all including removed)
    generate_quality_report(attacks, all_scores, ids_to_remove)

    # Filter and renumber
    final = [a for a in attacks if a["id"] not in ids_to_remove]
    for idx, atk in enumerate(final, start=1):
        atk["id"] = f"ATK-{idx:03d}"
        # Remove internal scoring metadata
        for k in list(atk.keys()):
            if k.startswith("_"):
                del atk[k]

    # Re-save
    difficulty_dist = {}
    for a in final:
        d = a.get("detection_difficulty", "Unknown")
        difficulty_dist[d] = difficulty_dist.get(d, 0) + 1

    output = {
        "metadata": {
            **data.get("metadata", {}),
            "critiqued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_attacks": len(final),
            "difficulty_distribution": difficulty_dist,
            "removed_count": len(ids_to_remove),
        },
        "attacks": final,
    }

    with open(taxonomy_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    log.info(f"\nTaxonomy updated: {len(final)} attacks ({len(ids_to_remove)} removed)")
    log.info(f"Saved -> {taxonomy_path}")


# -- CLI -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quality critique pass on taxonomy.json",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",     type=Path, default=TAXONOMY_PATH)
    parser.add_argument("--threshold", type=float, default=6.0,  help="Min quality score (0-10)")
    parser.add_argument("--similarity",type=float, default=0.70, help="Duplicate similarity threshold (0-1)")
    parser.add_argument("--no-enrich", action="store_true",      help="Skip enrichment of weak attacks")
    parser.add_argument("--batch",     type=int,  default=8,     help="Scoring batch size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.input.exists():
        log.error(f"Not found: {args.input} -- run taxonomy_generator.py first")
        sys.exit(1)

    run_critique(
        taxonomy_path=args.input,
        quality_threshold=args.threshold,
        similarity_threshold=args.similarity,
        enrich_weak_attacks=not args.no_enrich,
        batch_size=args.batch,
    )
