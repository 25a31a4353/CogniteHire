"""
main.py — CogniteHire CLI Runner
=================================
Usage:
    python main.py

  -> Loads data/job_description.json + data/candidates.json
  -> Runs the full ranking pipeline
  -> Prints ranked results to console
  -> Saves data/ranked_output.csv
  -> Prints: "Done. Ranked output saved to data/ranked_output.csv"
"""

from __future__ import annotations
import sys
import io

# Force UTF-8 output on Windows so emoji/unicode prints correctly
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import json
import os
import sys
import time
import csv
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — add cognitehire/ to sys.path so `src.*` imports work
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from src.jd_parser import parse_jd
from src.embedder import batch_compute_similarities
from src.candidate_scorer import score_all_candidates
from src.ranker import rank_candidates, format_ranked_table, compute_summary_stats
from src.llm_reranker import llm_rerank


# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------

JD_PATH = BASE_DIR / "data" / "job_description.json"
CANDIDATES_PATH = BASE_DIR / "data" / "candidates.json"
OUTPUT_CSV_PATH = BASE_DIR / "data" / "ranked_output.csv"

CSV_COLUMNS = [
    "rank",
    "candidate_id",
    "candidate_name",
    "position_applied",
    "hiring_priority",
    "current_role",
    "years_experience",
    "overall_score",
    "semantic_score",
    "skill_graph_score",
    "skill_match_pct_score",
    "technical_score_pts",
    "experience_score",
    "priority_score",
    "availability_score",
    "skill_match_pct",
    "technical_score",
    "availability",
    "location_preference",
    "deployment_location",
    "location_match",
    "key_strengths",
    "skill_gaps",
    "remarks",
    "final_status",
    "recommendation",
    "explanation",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict | list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_ranked_csv(ranked: list, output_path: Path) -> None:
    """Save ranked candidates to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for c in ranked:
            breakdown = c.get("score_breakdown", {})
            writer.writerow({
                "rank":                c.get("rank"),
                "candidate_id":        c.get("id", ""),
                "candidate_name":      c.get("name", ""),
                "position_applied":    c.get("position_applied", c.get("current_role", "")),
                "hiring_priority":     c.get("hiring_priority", ""),
                "current_role":        c.get("current_role", ""),
                "years_experience":    c.get("years_experience", 0),
                "overall_score":       round(c.get("overall_score", 0), 2),
                "semantic_score":      round(breakdown.get("semantic_score", 0), 2),
                "skill_graph_score":   round(breakdown.get("skill_score", 0), 2),
                "skill_match_pct_score": round(breakdown.get("skill_match_pct_score", 0), 2),
                "technical_score_pts": round(breakdown.get("technical_score_pts", 0), 2),
                "experience_score":    round(breakdown.get("experience_score", 0), 2),
                "priority_score":      round(breakdown.get("priority_score", 0), 2),
                "availability_score":  round(breakdown.get("availability_score", 0), 2),
                "skill_match_pct":     c.get("skill_match_pct", 0),
                "technical_score":     c.get("technical_score", 0),
                "availability":        c.get("availability", ""),
                "location_preference": c.get("location_preference", ""),
                "deployment_location": c.get("deployment_location", ""),
                "location_match":      c.get("location_match", False),
                "key_strengths":       " | ".join(c.get("key_strengths", [])),
                "skill_gaps":          " | ".join(c.get("gaps", [])),
                "remarks":             c.get("remarks", ""),
                "final_status":        c.get("final_status", ""),
                "recommendation":      c.get("recommendation", ""),
                "explanation":         c.get("explanation", ""),
            })


def print_banner():
    banner = """
+==================================================================+
|         CogniteHire -- Intelligent Candidate Ranking System      |
|         India.Runs Hackathon 2026 | Track 1: Data & AI           |
|         By Medicharla Shanmukheswara | B.Tech AI                 |
+==================================================================+
"""
    print(banner)


def print_summary(stats: dict):
    print("\n" + "=" * 60)
    print("  [SUMMARY] RANKING SUMMARY")
    print("=" * 60)
    print(f"  Total Candidates  : {stats['total_candidates']}")
    print(f"  Top Score         : {stats['top_score']:.1f}/100")
    print(f"  Average Score     : {stats['avg_score']:.1f}/100")
    print(f"  Strong Fits       : {stats['strong_fits']}")
    print(f"  Good Fits         : {stats['good_fits']}")
    print(f"  Moderate Fits     : {stats['moderate_fits']}")
    print(f"  Weak Fits         : {stats['weak_fits']}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline() -> list:
    """Execute the full CogniteHire ranking pipeline. Returns ranked list."""
    print_banner()
    t0 = time.time()

    # 1. Load data
    print("[*] Loading job description...")
    raw_jd = load_json(JD_PATH)
    jd = parse_jd(raw_jd)
    print(f"   [OK] JD: '{jd['title']}' at {jd['company']}")
    print(f"   Required skills: {', '.join(jd['required_skills'])}")

    print("\n[*] Loading candidates...")
    candidates = load_json(CANDIDATES_PATH)
    print(f"   [OK] {len(candidates)} candidates loaded.")

    # 2. Compute semantic similarities (batched for speed)
    print("\n[*] Computing semantic embeddings...")
    similarities = batch_compute_similarities(candidates, jd)
    print(f"   [OK] Embeddings computed for {len(similarities)} candidates.")

    # 3. Score all candidates
    print("\n[*] Scoring candidates (multi-signal engine)...")
    scored = score_all_candidates(candidates, jd, semantic_similarities=similarities)
    print("   [OK] Scores computed.")

    # 4. Rank
    print("\n[*] Ranking candidates...")
    ranked = rank_candidates(scored)

    # 5. Optional LLM re-ranking
    print("\n[*] Checking for LLM re-ranking (optional)...")
    ranked = llm_rerank(ranked, jd)

    elapsed = time.time() - t0
    print(f"\n[*] Pipeline completed in {elapsed:.2f}s\n")

    return ranked


def main():
    try:
        ranked = run_pipeline()
    except FileNotFoundError as e:
        print(f"\n[ERROR] File not found: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Pipeline error: {e}")
        raise

    # Print ranked table
    print("\n" + "=" * 110)
    print("  [RANKED CANDIDATES]")
    print("=" * 110)
    print(format_ranked_table(ranked))

    # Print summary stats
    stats = compute_summary_stats(ranked)
    print_summary(stats)

    # Save CSV
    print(f"\n[*] Saving output to {OUTPUT_CSV_PATH}...")
    save_ranked_csv(ranked, OUTPUT_CSV_PATH)

    print(f"\n[DONE] Ranked output saved to data/ranked_output.csv")
    print("   Launch dashboard: streamlit run app.py\n")


if __name__ == "__main__":
    main()
