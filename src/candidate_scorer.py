"""
candidate_scorer.py — CogniteHire Multi-Signal Scoring Engine (v2)
===================================================================
Computes a weighted 100-point score for each candidate.

Signal breakdown (v2 — enriched dataset):
  Semantic similarity      20 pts  (sentence-transformer cosine similarity)
  Skill graph match        20 pts  (direct + graph-hop expanded matching)
  Pre-computed skill match 20 pts  (skill_match_pct from dataset × 20)
  Technical score          15 pts  (technical_score/10 × 15)
  Experience match         10 pts  (years vs requirement)
  Hiring priority          10 pts  (Immediate=10, Standard=6, Can Wait=3)
  Availability             5 pts   (Immediate=5, 15 Days=4, 20 Days=3, 30 Days=2)
"""

from __future__ import annotations
from typing import Dict, List, Tuple

from src.embedder import compute_semantic_similarity
from src.skill_graph import graph_match_score


# ---------------------------------------------------------------------------
# Weight constants
# ---------------------------------------------------------------------------

WEIGHTS = {
    "semantic":        20,
    "skill_graph":     20,
    "skill_match_pct": 20,
    "technical_score": 15,
    "experience":      10,
    "hiring_priority": 10,
    "availability":    5,
}

PRIORITY_SCORES = {
    "immediate": 1.0,
    "standard":  0.6,
    "can wait":  0.3,
}

AVAILABILITY_SCORES = {
    "immediate": 1.0,
    "15 days":   0.80,
    "20 days":   0.60,
    "30 days":   0.40,
}

EDUCATION_HIERARCHY = [
    "phd", "ph.d", "doctorate",
    "m.tech", "mtech", "m.s.", "m.e.", "mba", "master",
    "b.tech", "btech", "b.e.", "be", "bachelor", "b.des",
    "b.sc", "bsc", "diploma",
]

RECOMMENDATION_THRESHOLDS = {
    "Strong Fit":   75,
    "Good Fit":     55,
    "Moderate Fit": 35,
    "Weak Fit":     0,
}


# ---------------------------------------------------------------------------
# Individual signal scorers
# ---------------------------------------------------------------------------

def _score_semantic(similarity: float) -> float:
    return round(similarity * WEIGHTS["semantic"], 2)


def _score_skill_graph(
    candidate_skills: List[str],
    required_skills: List[str],
    preferred_skills: List[str],
) -> Tuple[float, Dict[str, str]]:
    if not required_skills:
        return 0.0, {}

    req_score, req_details = graph_match_score(candidate_skills, required_skills)

    pref_bonus = 0.0
    if preferred_skills:
        pref_score, _ = graph_match_score(candidate_skills, preferred_skills)
        pref_bonus = pref_score * 0.2

    combined = min(req_score + pref_bonus, 1.0)
    points = round(combined * WEIGHTS["skill_graph"], 2)
    return points, req_details


def _score_skill_match_pct(skill_match_pct: float) -> float:
    """Use the pre-computed skill match percentage from the dataset."""
    normalised = min(skill_match_pct / 100.0, 1.0)
    return round(normalised * WEIGHTS["skill_match_pct"], 2)


def _score_technical(technical_score: float) -> float:
    """Use the technical score (out of 10) from the dataset."""
    normalised = min(technical_score / 10.0, 1.0)
    return round(normalised * WEIGHTS["technical_score"], 2)


def _score_experience(
    candidate_years: float,
    required_years: float,
) -> float:
    if required_years <= 0:
        return float(WEIGHTS["experience"])
    ratio = min(candidate_years / required_years, 1.5)
    normalised = min(ratio, 1.0)
    return round(normalised * WEIGHTS["experience"], 2)


def _score_hiring_priority(hiring_priority: str) -> float:
    """Immediate = max points; Standard = medium; Can Wait = minimum."""
    key = hiring_priority.strip().lower()
    factor = PRIORITY_SCORES.get(key, 0.5)
    return round(factor * WEIGHTS["hiring_priority"], 2)


def _score_availability(availability: str) -> float:
    """Score based on how soon the candidate can join."""
    key = availability.strip().lower()
    # Try exact match first
    factor = AVAILABILITY_SCORES.get(key, None)
    if factor is None:
        # Fuzzy: extract number of days
        import re
        m = re.search(r'(\d+)', key)
        if m:
            days = int(m.group(1))
            if days <= 7:
                factor = 0.95
            elif days <= 15:
                factor = 0.80
            elif days <= 20:
                factor = 0.60
            elif days <= 30:
                factor = 0.40
            else:
                factor = 0.20
        else:
            factor = 0.5  # unknown
    return round(factor * WEIGHTS["availability"], 2)


def _score_location_match(
    location_preference: str,
    deployment_location: str,
) -> bool:
    """True if candidate's location preference matches deployment."""
    if not location_preference or not deployment_location:
        return False
    loc = location_preference.strip().lower()
    dep = deployment_location.strip().lower()
    return loc == dep or dep == "remote"


# ---------------------------------------------------------------------------
# Strength / gap analysis
# ---------------------------------------------------------------------------

def _get_key_strengths(
    candidate_skills: List[str],
    required_skills: List[str],
    preferred_skills: List[str],
    match_details: Dict[str, str],
    top_n: int = 3,
) -> List[str]:
    all_jd_skills = required_skills + preferred_skills
    candidate_set = {s.lower(): s for s in candidate_skills}
    direct = [s for s in all_jd_skills if s.lower() in candidate_set]
    hop = [
        s for s, how in match_details.items()
        if how not in ("direct", "missing") and s not in direct
    ]
    return (direct + hop)[:top_n]


def _get_skill_gaps(
    candidate_skills: List[str],
    required_skills: List[str],
    match_details: Dict[str, str],
) -> List[str]:
    return [skill for skill, how in match_details.items() if how == "missing"]


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def score_candidate(
    candidate: Dict,
    jd: Dict,
    semantic_similarity: float | None = None,
) -> Dict:
    """
    Compute the full multi-signal score for a single candidate.

    Uses both the rich dataset fields (skill_match_pct, technical_score,
    hiring_priority, availability) AND the AI signals (semantic similarity,
    knowledge graph matching).
    """
    # 1. Semantic similarity
    if semantic_similarity is None:
        semantic_similarity = compute_semantic_similarity(candidate, jd)
    sem_points = _score_semantic(semantic_similarity)

    # 2. Skill graph match (candidate skills vs their role's required skills)
    candidate_skills = candidate.get("skills", [])
    # Use role-specific required_skills if available, fall back to JD
    required_skills = candidate.get("required_skills") or jd.get("required_skills", [])
    preferred_skills = jd.get("preferred_skills", [])

    skill_points, match_details = _score_skill_graph(
        candidate_skills, required_skills, preferred_skills
    )

    # 3. Pre-computed skill match % from dataset
    skill_match_pct = float(candidate.get("skill_match_pct", 0))
    skill_pct_points = _score_skill_match_pct(skill_match_pct)

    # 4. Technical score from dataset
    technical_score = float(candidate.get("technical_score", 0))
    tech_points = _score_technical(technical_score)

    # 5. Experience match
    candidate_years = float(candidate.get("years_experience", 0))
    required_years = float(jd.get("min_experience_years", 0))
    exp_points = _score_experience(candidate_years, required_years)

    # 6. Hiring priority
    hiring_priority = candidate.get("hiring_priority", "Standard")
    priority_points = _score_hiring_priority(hiring_priority)

    # 7. Availability
    availability = candidate.get("availability", "30 Days")
    avail_points = _score_availability(availability)

    # Location match — add small bonus to priority score (informational)
    location_match = _score_location_match(
        candidate.get("location_preference", ""),
        candidate.get("deployment_location", ""),
    )

    # Overall score
    overall = round(
        sem_points + skill_points + skill_pct_points + tech_points
        + exp_points + priority_points + avail_points,
        2
    )
    overall = min(overall, 100.0)

    # Strengths & gaps
    key_strengths = _get_key_strengths(
        candidate_skills, required_skills, preferred_skills, match_details
    )
    gaps = _get_skill_gaps(candidate_skills, required_skills, match_details)

    # Recommendation
    recommendation = "Weak Fit"
    for label, threshold in RECOMMENDATION_THRESHOLDS.items():
        if overall >= threshold:
            recommendation = label
            break

    return {
        "overall_score": overall,
        "score_breakdown": {
            "semantic_score":        sem_points,
            "skill_score":           skill_points,
            "skill_match_pct_score": skill_pct_points,
            "technical_score_pts":   tech_points,
            "experience_score":      exp_points,
            "priority_score":        priority_points,
            "availability_score":    avail_points,
        },
        "key_strengths":    key_strengths,
        "gaps":             gaps,
        "location_match":   location_match,
        "recommendation":   recommendation,
    }


def score_all_candidates(
    candidates: List[Dict],
    jd: Dict,
    semantic_similarities: List[float] | None = None,
) -> List[Dict]:
    """Score all candidates; return enriched list."""
    if semantic_similarities is None:
        semantic_similarities = [None] * len(candidates)

    results = []
    for candidate, sim in zip(candidates, semantic_similarities):
        scores = score_candidate(candidate, jd, semantic_similarity=sim)
        enriched = {**candidate, **scores}
        results.append(enriched)

    return results
