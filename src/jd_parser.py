"""
jd_parser.py — CogniteHire Job Description Parser
==================================================
Parses raw JD text (string) or a pre-structured dict into a canonical
structured form using regex + keyword matching — no external API required.
"""

from __future__ import annotations
import re
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Known skill vocabulary (used for extraction from raw text)
# ---------------------------------------------------------------------------

KNOWN_SKILLS = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "Go", "Rust",
    "React", "Node.js", "FastAPI", "Flask", "Django", "Spring Boot",
    "Express.js", "Next.js", "Vue.js",
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Cassandra",
    "Elasticsearch",
    "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Terraform",
    "Ansible", "CI/CD", "GitHub Actions", "Linux", "Git",
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "PyTorch", "TensorFlow", "Keras", "Scikit-learn",
    "Pandas", "NumPy", "Statistics", "Linear Algebra", "Probability",
    "Data Science", "Power BI", "Tableau",
    "LLM", "RAG", "Vector Databases", "Pinecone", "FAISS",
    "LangChain", "Hugging Face", "Transformers", "BERT", "GPT",
    "OpenAI API", "Gemini API",
    "MLOps", "Data Engineering", "Spark", "Kafka", "Airflow", "ETL",
    "REST API", "GraphQL", "Microservices", "System Design",
    "Agile", "Scrum",
]

EDUCATION_KEYWORDS = {
    "phd": "PhD",
    "ph.d": "PhD",
    "doctorate": "PhD",
    "m.tech": "M.Tech",
    "mtech": "M.Tech",
    "m.s.": "M.S.",
    "ms ": "M.S.",
    "m.e.": "M.E.",
    "mba": "MBA",
    "b.tech": "B.Tech",
    "btech": "B.Tech",
    "b.e.": "B.E.",
    "be ": "B.E.",
    "bachelor": "B.Tech",
    "b.sc": "B.Sc",
    "bsc": "B.Sc",
    "diploma": "Diploma",
}

ROLE_LEVEL_KEYWORDS = {
    "junior": "junior",
    "entry": "junior",
    "fresher": "junior",
    "associate": "junior",
    "mid": "mid",
    "intermediate": "mid",
    "senior": "senior",
    "sr.": "senior",
    "lead": "senior",
    "principal": "senior",
    "staff": "senior",
}

DOMAIN_KEYWORDS = {
    "machine learning": "AI/ML",
    "deep learning": "AI/ML",
    "nlp": "AI/ML",
    "ai": "AI/ML",
    "ml": "AI/ML",
    "data science": "Data Science",
    "data engineer": "Data Engineering",
    "backend": "Backend",
    "frontend": "Frontend",
    "full stack": "Full Stack",
    "fullstack": "Full Stack",
    "devops": "DevOps",
    "cloud": "Cloud",
    "security": "Security",
}


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_jd(jd_input: Dict | str) -> Dict:
    """
    Parse a job description into a canonical structured dict.

    Parameters
    ----------
    jd_input : dict | str
        Either a pre-structured dict (returned as-is with defaults filled)
        or raw text to parse with regex + keyword matching.

    Returns
    -------
    dict with keys:
        title, company, required_skills, preferred_skills,
        min_experience_years, education, domain, role_level, description
    """
    if isinstance(jd_input, dict):
        return _fill_defaults(jd_input)
    elif isinstance(jd_input, str):
        return _parse_from_text(jd_input)
    else:
        raise TypeError(f"jd_input must be dict or str, got {type(jd_input)}")


def _fill_defaults(jd: Dict) -> Dict:
    """Fill missing keys with sensible defaults."""
    return {
        "title": jd.get("title", "Software Engineer"),
        "company": jd.get("company", "Unknown Company"),
        "required_skills": jd.get("required_skills", []),
        "preferred_skills": jd.get("preferred_skills", []),
        "min_experience_years": int(jd.get("min_experience_years", 0)),
        "education": jd.get("education", "B.Tech or above"),
        "domain": jd.get("domain", _infer_domain(jd.get("required_skills", []))),
        "role_level": jd.get("role_level", _infer_role_level(jd.get("title", ""))),
        "description": jd.get("description", ""),
    }


def _parse_from_text(text: str) -> Dict:
    """Extract structured fields from raw JD text."""
    text_lower = text.lower()

    return {
        "title": _extract_title(text),
        "company": _extract_company(text),
        "required_skills": _extract_skills(text),
        "preferred_skills": _extract_preferred_skills(text),
        "min_experience_years": _extract_experience(text),
        "education": _extract_education(text),
        "domain": _infer_domain_from_text(text_lower),
        "role_level": _infer_role_level_from_text(text_lower),
        "description": text[:500],
    }


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------

def _extract_title(text: str) -> str:
    """Try to extract job title from first line or 'Title:' pattern."""
    match = re.search(r"(?:job\s+)?title\s*[:\-]\s*(.+)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0] if lines else "Software Engineer"


def _extract_company(text: str) -> str:
    """Extract company name if mentioned."""
    match = re.search(r"(?:company|at|@)\s*[:\-]?\s*([A-Z][A-Za-z\s]+(?:Inc|Ltd|AI|Technologies|Labs)?)", text)
    if match:
        return match.group(1).strip()
    return "Unknown Company"


def _extract_skills(text: str) -> List[str]:
    """Extract required skills by matching against known skill vocabulary."""
    found = []
    for skill in KNOWN_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text, re.IGNORECASE):
            found.append(skill)
    return found


def _extract_preferred_skills(text: str) -> List[str]:
    """Extract skills mentioned in 'preferred / nice to have' sections."""
    preferred_section = re.search(
        r"(?:preferred|nice.to.have|bonus|plus)[:\s]+(.*?)(?:\n\n|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not preferred_section:
        return []
    section_text = preferred_section.group(1)
    found = []
    for skill in KNOWN_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, section_text, re.IGNORECASE):
            found.append(skill)
    return found


def _extract_experience(text: str) -> int:
    """Extract minimum years of experience using regex."""
    patterns = [
        r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
        r'minimum\s+(\d+)\s+years?',
        r'at\s+least\s+(\d+)\s+years?',
        r'(\d+)\s*-\s*\d+\s+years?\s+(?:of\s+)?experience',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return 0


def _extract_education(text: str) -> str:
    """Extract education requirement."""
    text_lower = text.lower()
    for keyword, label in EDUCATION_KEYWORDS.items():
        if keyword in text_lower:
            return f"{label} or above"
    return "B.Tech or above"


def _infer_domain(required_skills: List[str]) -> str:
    """Infer domain from required skills."""
    skill_text = " ".join(required_skills).lower()
    return _infer_domain_from_text(skill_text)


def _infer_domain_from_text(text_lower: str) -> str:
    """Infer domain from raw text."""
    for keyword, domain in DOMAIN_KEYWORDS.items():
        if keyword in text_lower:
            return domain
    return "Software Engineering"


def _infer_role_level(title: str) -> str:
    """Infer role level from job title."""
    return _infer_role_level_from_text(title.lower())


def _infer_role_level_from_text(text_lower: str) -> str:
    """Infer role level from text."""
    for keyword, level in ROLE_LEVEL_KEYWORDS.items():
        if keyword in text_lower:
            return level
    return "mid"


if __name__ == "__main__":
    import json

    sample_dict = {
        "title": "Senior ML Engineer",
        "company": "Redrob AI",
        "required_skills": ["Python", "Machine Learning", "NLP", "PyTorch", "MLOps"],
        "preferred_skills": ["LLM", "RAG", "Docker", "AWS"],
        "min_experience_years": 3,
        "education": "B.Tech or above in CS/AI/Data Science",
        "domain": "AI/ML",
        "role_level": "senior",
        "description": "Looking for a Senior ML Engineer to build and deploy NLP models at scale.",
    }

    result = parse_jd(sample_dict)
    print("✅ Parsed JD:")
    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# JD Refinement (Chatspace)
# ---------------------------------------------------------------------------

def refine_jd_locally(current_jd: dict, prompt: str) -> dict:
    """Refine job description locally using simple regex / keyword rules."""
    import re
    updated = dict(current_jd)
    prompt_lower = prompt.lower().strip()

    # 1. Experience matching e.g. "5 years experience", "3+ years"
    exp_match = re.search(r'(\d+)\s*(?:\+|-)?\s*years?', prompt_lower)
    if exp_match:
        updated["min_experience_years"] = int(exp_match.group(1))

    # 2. Check for explicit "add X" or "require X"
    add_match = re.search(r'(?:add|require|include|need)\s+([a-zA-Z0-9#\+\.\s]+)', prompt_lower)
    remove_match = re.search(r'(?:remove|delete|exclude|no)\s+([a-zA-Z0-9#\+\.\s]+)', prompt_lower)

    # Search for any known skills in the prompt text
    mentioned_skills = []
    for skill in KNOWN_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, prompt, re.IGNORECASE):
            mentioned_skills.append(skill)

    if add_match:
        added_raw = add_match.group(1).strip()
        skills_to_add = [s.strip() for s in re.split(r'\b(?:and|or|&)\b|[,;|]', added_raw) if s.strip()]
        for skill_to_add in skills_to_add:
            matches = [s for s in KNOWN_SKILLS if s.lower() == skill_to_add.lower()]
            added_skill = matches[0] if matches else skill_to_add.title()
            if added_skill not in updated["required_skills"]:
                updated["required_skills"].append(added_skill)
    elif remove_match:
        removed_raw = remove_match.group(1).strip()
        skills_to_remove = [s.strip().lower() for s in re.split(r'\b(?:and|or|&)\b|[,;|]', removed_raw) if s.strip()]
        updated["required_skills"] = [s for s in updated["required_skills"] if s.lower() not in skills_to_remove]
        updated["preferred_skills"] = [s for s in updated["preferred_skills"] if s.lower() not in skills_to_remove]
    else:
        # If the user just typed some skills like "python, sql, aws", add them!
        if mentioned_skills:
            for ms in mentioned_skills:
                if ms not in updated["required_skills"]:
                    updated["required_skills"].append(ms)
        
        # Try to infer job title
        for role_kw in ["developer", "engineer", "analyst", "manager", "designer", "consultant", "scientist", "fresher", "intern"]:
            if role_kw in prompt_lower:
                title_clean = re.sub(
                    r'^(?:looking\s+for\s+(?:a\s+)?|need\s+(?:a\s+)?|hire\s+(?:a\s+)?|want\s+(?:a\s+)?|search\s+for\s+(?:a\s+)?|find\s+(?:a\s+)?|hiring\s+(?:a\s+)?|we\s+are\s+hiring\s+(?:a\s+)?|i\s+want\s+to\s+hire\s+(?:a\s+)?)',
                    '',
                    prompt,
                    flags=re.IGNORECASE
                ).strip()
                
                # Title case other words but keep specific acronyms capitalized
                words = title_clean.split()
                title_words = []
                for w in words:
                    w_lower = w.lower()
                    if w_lower in ["mlops", "ml", "ai"]:
                        title_words.append("MLOps" if w_lower == "mlops" else w.upper())
                    else:
                        title_words.append(w.capitalize())
                updated["title"] = " ".join(title_words)
                break

    return updated


def refine_jd_with_gemini(current_jd: dict, prompt: str, api_key: str) -> dict:
    """Use Gemini API to refine the job description based on user prompt."""
    import re
    import json
    import google.generativeai as genai
    genai.configure(api_key=api_key)

    system_instructions = """You are an AI assistant helping a recruiter build and refine a structured Job Description (JD).
Update the current Job Description JSON based on the user's request. Keep the other fields intact or refine them logically to fit.
For required_skills, list technical skills that are essential.
Return ONLY valid JSON matching this schema:
{
  "title": "Job Title",
  "company": "Company Name",
  "required_skills": ["Skill1", "Skill2"],
  "preferred_skills": ["Skill3", "Skill4"],
  "min_experience_years": 3,
  "education": "Degree requirements",
  "domain": "Technology / Business / etc.",
  "role_level": "junior / mid / senior",
  "description": "Short description of the role"
}"""

    prompt_text = f"""Current Job Description:
{json.dumps(current_jd, indent=2)}

User request/input:
"{prompt}"

Updated JSON:"""

    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(
        prompt_text,
        generation_config=genai.types.GenerationConfig(
            temperature=0.2,
            max_output_tokens=512,
        ),
    )
    res_text = response.text

    # Extract JSON block
    match = re.search(r'\{.*\}', res_text, re.DOTALL)
    if match:
        return json.loads(match.group())
    else:
        return json.loads(res_text)

