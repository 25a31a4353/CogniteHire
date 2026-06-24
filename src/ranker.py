"""
ranker.py — CogniteHire Final Ranking Engine
============================================
Sorts scored candidates by overall_score, assigns rank + percentile,
and generates a human-readable one-line explanation per candidate.
"""

from __future__ import annotations
from typing import Dict, List


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_candidates(scored_candidates: List[Dict]) -> List[Dict]:
    """
    Sort candidates by overall_score descending, add rank and percentile.

    Parameters
    ----------
    scored_candidates : list of dicts
        Each dict must have 'overall_score' and 'recommendation' keys
        (as returned by candidate_scorer.score_all_candidates).

    Returns
    -------
    List of dicts sorted by rank (best first), with additional keys:
        rank, percentile, explanation
    """
    if not scored_candidates:
        return []

    # Sort descending by score, then by name for ties
    sorted_candidates = sorted(
        scored_candidates,
        key=lambda c: (-c.get("overall_score", 0), c.get("name", "")),
    )

    n = len(sorted_candidates)

    ranked = []
    for i, candidate in enumerate(sorted_candidates):
        rank = i + 1
        # Percentile: rank 1 = 99th, rank n = max(1, 100 - 99*(n-1)/(n-1)) roughly
        if n == 1:
            percentile = 99
        else:
            percentile = round(99 - (rank - 1) * 98 / (n - 1))

        explanation = _generate_explanation(candidate, rank, n)

        ranked.append({
            **candidate,
            "rank": rank,
            "percentile": percentile,
            "explanation": explanation,
        })

    return ranked


# ---------------------------------------------------------------------------
# Explanation generator
# ---------------------------------------------------------------------------

def _generate_explanation(candidate: Dict, rank: int, total: int) -> str:
    """Generate a concise one-line explanation for a candidate's ranking."""
    name = candidate.get("name", "Candidate")
    score = candidate.get("overall_score", 0)
    recommendation = candidate.get("recommendation", "Moderate Fit")
    years = candidate.get("years_experience", 0)
    strengths = candidate.get("key_strengths", [])
    gaps = candidate.get("gaps", [])

    breakdown = candidate.get("score_breakdown", {})
    sem_score = breakdown.get("semantic_score", 0)
    skill_score = breakdown.get("skill_score", 0)

    # Build explanation parts
    parts = []

    # Opening
    if rank == 1:
        parts.append(f"[TOP] Top candidate")
    elif rank <= 3:
        parts.append(f"[TOP-3] Top-3 candidate")
    elif rank <= int(total * 0.3):
        parts.append(f"[STRONG] Strong contender")
    else:
        parts.append(f"Ranked #{rank}")

    parts.append(f"with {score:.1f}/100 ({recommendation}).")

    # Strengths
    if strengths:
        skill_str = ", ".join(strengths[:3])
        parts.append(f"Key strengths: {skill_str}.")

    # Experience context
    if years >= 5:
        parts.append(f"{years} years of solid experience.")
    elif years >= 3:
        parts.append(f"{years} years experience — meets requirement.")
    elif years > 0:
        parts.append(f"{years} year(s) experience — slightly below requirement.")

    # Semantic signal
    if sem_score >= 28:
        parts.append("Strong semantic alignment with JD.")
    elif sem_score >= 20:
        parts.append("Good semantic alignment with JD.")

    # Gaps (only if meaningful)
    if gaps and len(gaps) <= 3:
        gap_str = ", ".join(gaps[:3])
        parts.append(f"Missing: {gap_str}.")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def compute_summary_stats(ranked_candidates: List[Dict]) -> Dict:
    """Compute summary statistics for the ranked list."""
    if not ranked_candidates:
        return {}

    scores = [c.get("overall_score", 0) for c in ranked_candidates]
    recommendations = [c.get("recommendation", "") for c in ranked_candidates]

    return {
        "total_candidates": len(ranked_candidates),
        "top_score": max(scores),
        "avg_score": round(sum(scores) / len(scores), 2),
        "strong_fits": recommendations.count("Strong Fit"),
        "good_fits": recommendations.count("Good Fit"),
        "moderate_fits": recommendations.count("Moderate Fit"),
        "weak_fits": recommendations.count("Weak Fit"),
        "score_distribution": {
            "80+": sum(1 for s in scores if s >= 80),
            "60-79": sum(1 for s in scores if 60 <= s < 80),
            "40-59": sum(1 for s in scores if 40 <= s < 60),
            "<40": sum(1 for s in scores if s < 40),
        },
    }


def format_ranked_table(ranked_candidates: List[Dict]) -> str:
    """
    Format ranked candidates as a pretty console table.

    Returns
    -------
    str : formatted table string
    """
    if not ranked_candidates:
        return "No candidates to display."

    header = (
        f"{'Rank':<6} {'Name':<22} {'Role':<28} {'Yrs':>4} "
        f"{'Score':>7} {'Recommendation':<16} {'Key Strengths'}"
    )
    sep = "-" * 110

    rows = [header, sep]

    for c in ranked_candidates:
        rank = c.get("rank", "?")
        name = c.get("name", "Unknown")[:21]
        role = c.get("current_role", "")[:27]
        yrs = c.get("years_experience", 0)
        score = c.get("overall_score", 0)
        rec = c.get("recommendation", "")
        strengths = ", ".join(c.get("key_strengths", [])[:2])

        # ASCII rank indicators
        if rank == 1:
            medal = "[#1]"
        elif rank == 2:
            medal = "[#2]"
        elif rank == 3:
            medal = "[#3]"
        else:
            medal = f"#{rank:<3}"

        rows.append(
            f"{str(medal):<6} {name:<22} {role:<28} {yrs:>4} "
            f"{score:>7.1f} {rec:<16} {strengths}"
        )

    return "\n".join(rows)


if __name__ == "__main__":
    # Quick smoke test with fake data
    sample_scored = [
        {
            "name": "Priya Sharma",
            "current_role": "ML Engineer",
            "years_experience": 4,
            "overall_score": 82.5,
            "recommendation": "Strong Fit",
            "key_strengths": ["Python", "PyTorch", "NLP"],
            "gaps": [],
            "score_breakdown": {
                "semantic_score": 30.0,
                "skill_score": 23.0,
                "experience_score": 20.0,
                "behavioral_score": 7.5,
                "education_score": 5.0,
            },
        },
        {
            "name": "Kiran Reddy",
            "current_role": "Data Science Intern",
            "years_experience": 1,
            "overall_score": 41.0,
            "recommendation": "Moderate Fit",
            "key_strengths": ["Python", "Scikit-learn"],
            "gaps": ["PyTorch", "MLOps"],
            "score_breakdown": {
                "semantic_score": 18.0,
                "skill_score": 10.0,
                "experience_score": 7.0,
                "behavioral_score": 3.0,
                "education_score": 3.0,
            },
        },
    ]

    ranked = rank_candidates(sample_scored)
    print(format_ranked_table(ranked))
    stats = compute_summary_stats(ranked)
    print(f"\n📊 Stats: {stats}")
