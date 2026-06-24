"""
embedder.py — CogniteHire Semantic Embedding Engine
====================================================
Uses sentence-transformers 'all-MiniLM-L6-v2' to encode candidate
profiles and job descriptions, then computes cosine similarity.
Embeddings are cached in-memory for the session.
"""

from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np

# Lazy import — defers heavy model load until first use
_model = None
_cache: Dict[str, np.ndarray] = {}


def _get_model():
    """Load the sentence-transformer model (once, cached globally)."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("[*] Loading embedding model (all-MiniLM-L6-v2)...")
            _model = SentenceTransformer("all-MiniLM-L6-v2")
            print("[OK] Embedding model loaded.")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
    return _model


# ---------------------------------------------------------------------------
# Text representation builders
# ---------------------------------------------------------------------------

def build_candidate_text(candidate: Dict) -> str:
    """
    Build a rich text representation of a candidate for embedding.
    Combines role, skills, education, and experience into one passage.
    """
    parts = []

    role = candidate.get("current_role", "")
    if role:
        parts.append(f"Role: {role}.")

    yrs = candidate.get("years_experience", 0)
    parts.append(f"Experience: {yrs} years.")

    edu = candidate.get("education", {})
    if isinstance(edu, dict):
        deg = edu.get("degree", "")
        field = edu.get("field", "")
        parts.append(f"Education: {deg} in {field}.")
    elif isinstance(edu, str):
        parts.append(f"Education: {edu}.")

    skills = candidate.get("skills", [])
    if skills:
        parts.append(f"Skills: {', '.join(skills)}.")

    certs = candidate.get("certifications", [])
    if certs:
        parts.append(f"Certifications: {', '.join(certs)}.")

    summary = candidate.get("summary", "")
    if summary:
        parts.append(summary)

    return " ".join(parts)


def build_jd_text(jd: Dict) -> str:
    """
    Build a rich text representation of a job description for embedding.
    """
    parts = []

    title = jd.get("title", "")
    if title:
        parts.append(f"Job Title: {title}.")

    domain = jd.get("domain", "")
    if domain:
        parts.append(f"Domain: {domain}.")

    level = jd.get("role_level", "")
    if level:
        parts.append(f"Level: {level}.")

    req_skills = jd.get("required_skills", [])
    if req_skills:
        parts.append(f"Required skills: {', '.join(req_skills)}.")

    pref_skills = jd.get("preferred_skills", [])
    if pref_skills:
        parts.append(f"Preferred skills: {', '.join(pref_skills)}.")

    min_exp = jd.get("min_experience_years", 0)
    parts.append(f"Minimum experience: {min_exp} years.")

    edu = jd.get("education", "")
    if edu:
        parts.append(f"Education: {edu}.")

    desc = jd.get("description", "")
    if desc:
        parts.append(desc)

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Embedding + similarity
# ---------------------------------------------------------------------------

def encode(text: str) -> np.ndarray:
    """Encode a single text string into an embedding vector (cached)."""
    if text in _cache:
        return _cache[text]
    model = _get_model()
    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    _cache[text] = embedding
    return embedding


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Cosine similarity between two unit-normalised vectors.
    Since vectors are L2-normalised, this is just the dot product.
    Returns a value in [0, 1] (clipped to avoid floating-point issues).
    """
    score = float(np.dot(vec_a, vec_b))
    return float(np.clip(score, 0.0, 1.0))


def compute_semantic_similarity(candidate: Dict, jd: Dict) -> float:
    """
    Compute cosine similarity between a candidate profile and a JD.

    Returns
    -------
    float : similarity score in [0, 1]
    """
    cand_text = build_candidate_text(candidate)
    jd_text = build_jd_text(jd)

    cand_vec = encode(cand_text)
    jd_vec = encode(jd_text)

    return cosine_similarity(cand_vec, jd_vec)


def batch_compute_similarities(candidates: List[Dict], jd: Dict) -> List[float]:
    """
    Efficiently compute similarities for a list of candidates.
    Batches encoding for speed.

    Returns
    -------
    List[float] : similarity score for each candidate
    """
    model = _get_model()

    jd_text = build_jd_text(jd)
    jd_vec = encode(jd_text)

    texts = [build_candidate_text(c) for c in candidates]

    # Batch encode (much faster than one-by-one)
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Cache for individual lookups later
    for text, emb in zip(texts, embeddings):
        _cache[text] = emb

    similarities = [cosine_similarity(jd_vec, emb) for emb in embeddings]
    return similarities


def clear_cache():
    """Clear the in-memory embedding cache."""
    global _cache
    _cache = {}
    print("🗑️  Embedding cache cleared.")


if __name__ == "__main__":
    sample_candidate = {
        "current_role": "ML Engineer",
        "years_experience": 4,
        "education": {"degree": "B.Tech", "field": "Computer Science"},
        "skills": ["Python", "PyTorch", "NLP", "MLOps", "Docker"],
        "certifications": ["AWS ML Specialty"],
    }
    sample_jd = {
        "title": "Senior ML Engineer",
        "domain": "AI/ML",
        "role_level": "senior",
        "required_skills": ["Python", "Machine Learning", "NLP", "PyTorch", "MLOps"],
        "preferred_skills": ["LLM", "RAG", "Docker"],
        "min_experience_years": 3,
        "description": "Build and deploy NLP models at scale.",
    }
    score = compute_semantic_similarity(sample_candidate, sample_jd)
    print(f"✅ Semantic similarity: {score:.4f}")
