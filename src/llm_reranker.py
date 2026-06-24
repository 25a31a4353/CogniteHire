"""
llm_reranker.py — CogniteHire Gemini-Powered Re-Ranker
=======================================================
Optionally uses Google Gemini API (gemini-1.5-flash, free tier) to re-rank
the top-10 candidates with AI-generated justifications.

Graceful degradation:
  - No GEMINI_API_KEY in .env  → skips silently, returns original ranking
  - API call fails             → logs warning, returns original ranking
  - Parsing fails              → returns original ranking unchanged

Usage:
  GEMINI_API_KEY=your_key_here  (in .env file)
"""

from __future__ import annotations
import os
import json
import re
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _load_api_key() -> Optional[str]:
    """Load Gemini API key from environment (via python-dotenv)."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass  # dotenv not installed; fall back to OS env

    return os.environ.get("GEMINI_API_KEY", "").strip() or None


def _build_prompt(candidates: List[Dict], jd: Dict) -> str:
    """Build the re-ranking prompt for Gemini."""
    jd_summary = (
        f"Job: {jd.get('title', 'N/A')} at {jd.get('company', 'N/A')}\n"
        f"Required Skills: {', '.join(jd.get('required_skills', []))}\n"
        f"Preferred Skills: {', '.join(jd.get('preferred_skills', []))}\n"
        f"Min Experience: {jd.get('min_experience_years', 0)} years\n"
        f"Role Level: {jd.get('role_level', 'N/A')}\n"
        f"Description: {jd.get('description', '')[:300]}"
    )

    candidate_lines = []
    for i, c in enumerate(candidates, 1):
        skills = ", ".join(c.get("skills", [])[:10])
        candidate_lines.append(
            f"{i}. {c.get('name', 'Unknown')} | "
            f"{c.get('years_experience', 0)}yr {c.get('current_role', '')} | "
            f"Score: {c.get('overall_score', 0):.1f} | "
            f"Skills: {skills}"
        )

    candidates_str = "\n".join(candidate_lines)

    return f"""You are an expert AI technical recruiter. Re-rank the following top-10 candidates for this job.

JOB DESCRIPTION:
{jd_summary}

CANDIDATES (currently ranked by algorithmic score):
{candidates_str}

Instructions:
1. Analyze the candidates considering skills, experience, and fit for this specific role.
2. Provide your re-ranked order as a JSON array of candidate names in order (best first).
3. Include a brief justification (1-2 sentences) for your top 3 choices.
4. Return ONLY valid JSON in this exact format:

{{
  "reranked_order": ["Name1", "Name2", "Name3", ...all 10 names...],
  "justifications": {{
    "Name1": "Justification for rank 1",
    "Name2": "Justification for rank 2",
    "Name3": "Justification for rank 3"
  }}
}}"""


def _parse_gemini_response(response_text: str, original_candidates: List[Dict]) -> Optional[Dict]:
    """
    Parse Gemini's JSON response.

    Returns
    -------
    dict with 'reranked_order' and 'justifications', or None on failure.
    """
    # Try to extract JSON block from response
    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if not json_match:
        logger.warning("LLM reranker: No JSON found in Gemini response.")
        return None

    try:
        parsed = json.loads(json_match.group())
        reranked_order = parsed.get("reranked_order", [])
        justifications = parsed.get("justifications", {})

        # Validate that all expected names are present
        original_names = {c.get("name", "") for c in original_candidates}
        if not all(name in original_names for name in reranked_order):
            logger.warning("LLM reranker: Some names in reranked_order don't match candidates.")

        return {"reranked_order": reranked_order, "justifications": justifications}
    except json.JSONDecodeError as e:
        logger.warning(f"LLM reranker: Failed to parse JSON: {e}")
        return None


def llm_rerank(ranked_candidates: List[Dict], jd: Dict) -> List[Dict]:
    """
    Optionally re-rank the top 10 candidates using Gemini API.

    Parameters
    ----------
    ranked_candidates : list
        Full ranked list (output from ranker.rank_candidates).
    jd : dict
        Parsed job description.

    Returns
    -------
    List of dicts with potentially updated ordering for top 10.
    If Gemini is unavailable or fails, returns original list unchanged.
    """
    api_key = _load_api_key()

    if not api_key:
        logger.info("LLM reranker: No GEMINI_API_KEY found. Skipping re-ranking.")
        return ranked_candidates

    top_10 = ranked_candidates[:10]
    rest = ranked_candidates[10:]

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)

        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = _build_prompt(top_10, jd)

        print("🤖 Querying Gemini API for intelligent re-ranking...")
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.3,
                max_output_tokens=1024,
            ),
        )

        response_text = response.text
        parsed = _parse_gemini_response(response_text, top_10)

        if parsed is None:
            return ranked_candidates

        # Reorder top 10 based on Gemini's suggestion
        name_to_candidate = {c.get("name", ""): c for c in top_10}
        reranked_order = parsed["reranked_order"]
        justifications = parsed["justifications"]

        reranked_top = []
        seen_names = set()

        for name in reranked_order:
            if name in name_to_candidate and name not in seen_names:
                cand = dict(name_to_candidate[name])
                # Add Gemini justification if available
                if name in justifications:
                    cand["llm_justification"] = justifications[name]
                reranked_top.append(cand)
                seen_names.add(name)

        # Add any candidates Gemini missed
        for cand in top_10:
            if cand.get("name", "") not in seen_names:
                reranked_top.append(cand)

        # Re-assign ranks after LLM reordering
        final_list = reranked_top + rest
        for i, cand in enumerate(final_list):
            cand["rank"] = i + 1
            n = len(final_list)
            if n == 1:
                cand["percentile"] = 99
            else:
                cand["percentile"] = round(99 - i * 98 / (n - 1))

        print(f"✅ Gemini re-ranking applied. Top candidate: {final_list[0].get('name', 'N/A')}")
        return final_list

    except ImportError:
        logger.warning("LLM reranker: google-generativeai not installed.")
        return ranked_candidates
    except Exception as e:
        logger.warning(f"LLM reranker: API call failed: {e}. Returning original ranking.")
        return ranked_candidates


if __name__ == "__main__":
    print("🔑 Checking for GEMINI_API_KEY...")
    key = _load_api_key()
    if key:
        print(f"✅ API key found (ending in ...{key[-4:]})")
    else:
        print("⚠️  No GEMINI_API_KEY found. LLM re-ranking will be skipped.")
