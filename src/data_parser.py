"""
data_parser.py — CogniteHire Real-Time Candidate Data Parser
===========================================================
Parses candidate data from multiple sources:
- CSV / Excel spreadsheets (maps headers dynamically)
- PDF resumes (uses Gemini API if available, falls back to rule-based matcher)
- ZIP archives containing resumes or spreadsheets
- JSON candidate profiles

Dynamically adapts candidate evaluations to match the active Job Description.
"""

from __future__ import annotations
import io
import os
import re
import json
import zipfile
import logging
from typing import Dict, List, Optional, Tuple

import pandas as pd
from pypdf import PdfReader

from src.jd_parser import KNOWN_SKILLS
from src.llm_reranker import _load_api_key

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Column mapping for spreadsheets
# ---------------------------------------------------------------------------

def map_columns(columns: List[str]) -> Dict[str, str]:
    """Map spreadsheet column headers to standard candidate dict keys."""
    mapping = {}
    col_mapping_rules = {
        "id": ["candidate id", "id", "candidate_id", "cid", "c_id"],
        "name": ["candidate name", "name", "candidate_name", "first name", "full name", "applicant name"],
        "current_role": ["current role", "role", "current_role", "designation", "job title", "current designation"],
        "position_applied": ["position applied", "applied for", "position", "applied", "position_applied", "applied role"],
        "hiring_priority": ["hiring priority", "priority", "hiring_priority", "priority status"],
        "required_skills": ["required skills", "required_skills", "req skills"],
        "skills": ["candidate skills", "skills", "candidate_skills", "technical skills", "all skills", "skillset"],
        "skill_match_pct": ["skill match", "match %", "skill match %", "skill_match_pct", "match percentage"],
        "technical_score": ["technical score", "tech score", "technical_score", "tech_score", "score (10)"],
        "years_experience": ["experience (years)", "experience", "years of experience", "years_experience", "exp", "total experience"],
        "location_preference": ["location preference", "location_preference", "preference location", "preferred location", "candidate location"],
        "deployment_location": ["deployment location", "deployment_location", "work location", "target location"],
        "availability": ["availability", "notice period", "join in", "available from"],
        "github_repos": ["github", "github repos", "github_repos", "github repositories"],
        "projects": ["projects", "number of projects", "projects count"],
        "certifications": ["certifications", "certs", "courses"],
        "remarks": ["remarks", "notes", "recruiter note", "feedback", "remarks / notes", "remarks status"],
        "final_status": ["final status", "status", "final_status", "status status"],
        "education": ["education", "degree", "qualification", "highest degree"],
        "summary": ["summary", "about", "profile", "description", "candidate summary"]
    }

    used_cols = set()
    for key, patterns in col_mapping_rules.items():
        for col in columns:
            if col in used_cols:
                continue
            col_lower = str(col).lower().strip()
            # Exact match or substring match
            if any(pat == col_lower or pat in col_lower for pat in patterns):
                mapping[col] = key
                used_cols.add(col)
                break
    return mapping


# ---------------------------------------------------------------------------
# Dynamic adaptation & cleanup
# ---------------------------------------------------------------------------

def clean_candidate_fields(cand: Dict, jd: Dict, index: int) -> Dict:
    """Clean, format and adapt candidate fields to align with the JD."""
    # 1. ID
    if not cand.get("id"):
        cand["id"] = f"CU{index+1:03d}"
    else:
        cand["id"] = str(cand["id"]).strip()

    # 2. Name
    cand["name"] = str(cand.get("name") or "Candidate").strip()

    # 3. Roles
    cand["current_role"] = str(cand.get("current_role") or "Software Engineer").strip()
    cand["position_applied"] = str(cand.get("position_applied") or jd.get("title") or cand["current_role"]).strip()

    # 4. Experience
    try:
        cand["years_experience"] = float(cand.get("years_experience") or 0)
    except (ValueError, TypeError):
        cand["years_experience"] = 0.0

    # 5. Skills & Required Skills
    for k in ["required_skills", "skills"]:
        val = cand.get(k)
        if not val:
            cand[k] = []
        elif isinstance(val, str):
            val = val.replace("**", "").replace("`", "")
            cand[k] = [s.strip() for s in re.split(r'[,;|•\n]', val) if s.strip()]
        elif isinstance(val, list):
            cand[k] = [str(s).strip() for s in val if str(s).strip()]
        else:
            cand[k] = []

    # Strip markdown bold formatting from required skills if present in table representation
    cand["skills"] = [s.replace("**", "").strip() for s in cand["skills"]]
    cand["required_skills"] = [s.replace("**", "").strip() for s in cand["required_skills"]]

    # 6. Adapt to Job Description requirements if empty
    jd_req_skills = jd.get("required_skills", [])
    if not cand.get("required_skills"):
        # Match candidate's skills with JD's required skills (case-insensitive)
        cand_skills_lower = {s.lower() for s in cand["skills"]}
        cand["required_skills"] = [s for s in jd_req_skills if s.lower() in cand_skills_lower]
        # Fall back to all required skills from JD so that the candidate scorer has criteria
        if not cand["required_skills"]:
            cand["required_skills"] = jd_req_skills

    # 7. Skill match percentage
    if cand.get("skill_match_pct") is None or cand.get("skill_match_pct") == "":
        cand_skills_lower = {s.lower() for s in cand["skills"]}
        jd_skills_lower = [s.lower() for s in jd_req_skills]
        if jd_skills_lower:
            match_count = sum(1 for s in jd_skills_lower if s in cand_skills_lower)
            cand["skill_match_pct"] = int((match_count / len(jd_skills_lower)) * 100)
        else:
            cand["skill_match_pct"] = 0
    else:
        try:
            s_val = str(cand["skill_match_pct"]).replace("%", "").strip()
            cand["skill_match_pct"] = float(s_val)
        except (ValueError, TypeError):
            cand["skill_match_pct"] = 0.0

    # 8. Technical score (0 to 10)
    if cand.get("technical_score") is None or cand.get("technical_score") == "":
        # Basic heuristic mapping from skill match %
        cand["technical_score"] = round((cand["skill_match_pct"] / 100.0) * 10.0, 1)
    else:
        try:
            val = float(cand["technical_score"])
            # Normalize scores like 85/100 to 8.5/10
            if val > 10.0:
                val = round(val / 10.0, 1)
            cand["technical_score"] = val
        except (ValueError, TypeError):
            cand["technical_score"] = 5.0

    # 9. Hiring priority (Immediate / Standard / Can Wait)
    priority = str(cand.get("hiring_priority") or "").strip().lower()
    if "immediate" in priority:
        cand["hiring_priority"] = "Immediate"
    elif "wait" in priority:
        cand["hiring_priority"] = "Can Wait"
    elif "standard" in priority or not priority:
        cand["hiring_priority"] = "Standard"
    else:
        # Default based on skill fit
        if cand["skill_match_pct"] >= 80:
            cand["hiring_priority"] = "Immediate"
        else:
            cand["hiring_priority"] = "Standard"

    # 10. Availability
    cand["availability"] = str(cand.get("availability") or "Immediate").strip()

    # 11. Locations
    cand["location_preference"] = str(cand.get("location_preference") or "Remote").strip()
    cand["deployment_location"] = str(cand.get("deployment_location") or "Bengaluru").strip()
    # Location match boolean
    cand["location_match"] = (
        cand["location_preference"].lower() == cand["deployment_location"].lower()
        or cand["deployment_location"].lower() == "remote"
    )

    # 12. Final status
    status = str(cand.get("final_status") or "").strip().title()
    if status in ["Selected", "Shortlisted", "Under Review", "Pipeline"]:
        cand["final_status"] = status
    else:
        # Infer status based on skill match
        if cand["skill_match_pct"] >= 75:
            cand["final_status"] = "Shortlisted"
        elif cand["skill_match_pct"] >= 50:
            cand["final_status"] = "Under Review"
        else:
            cand["final_status"] = "Pipeline"

    # 13. Education
    edu = cand.get("education")
    if not edu:
        cand["education"] = {"degree": "B.Tech", "field": "Computer Science"}
    elif isinstance(edu, str):
        edu_lower = edu.lower()
        if " in " in edu_lower:
            parts = edu.split(" in ", 1)
            cand["education"] = {"degree": parts[0].strip(), "field": parts[1].strip()}
        elif " of " in edu_lower:
            parts = edu.split(" of ", 1)
            cand["education"] = {"degree": parts[0].strip(), "field": parts[1].strip()}
        else:
            # Check for degrees
            found_deg = "B.Tech"
            for deg_kw in ["phd", "ph.d", "doctorate", "m.tech", "mtech", "ms ", "m.s.", "mba", "b.tech", "btech", "b.e.", "be ", "b.sc", "bsc"]:
                if deg_kw in text_lower:
                    found_deg = deg_kw.upper().replace(".","")
                    break
            cand["education"] = {"degree": found_deg, "field": edu.strip()}
    elif isinstance(edu, dict):
        cand["education"] = {
            "degree": str(edu.get("degree") or "B.Tech").strip(),
            "field": str(edu.get("field") or "Computer Science").strip()
        }

    # 14. Certifications
    certs = cand.get("certifications")
    if not certs:
        cand["certifications"] = []
    elif isinstance(certs, str):
        cand["certifications"] = [c.strip() for c in re.split(r'[,;|•\n]', certs) if c.strip()]
    elif isinstance(certs, list):
        cand["certifications"] = [str(c).strip() for c in certs if str(c).strip()]

    # 15. Remarks & Summary
    cand["remarks"] = str(cand.get("remarks") or "").strip()
    if not cand["remarks"]:
        cand["remarks"] = f"Candidate shows {cand['skill_match_pct']}% skill alignment with required stack."

    if not cand.get("summary"):
        cand["summary"] = (
            f"{cand['name']} is a {cand['current_role']} with {cand['years_experience']} years of experience. "
            f"Skills: {', '.join(cand['skills'][:6])}."
        )
    else:
        cand["summary"] = str(cand["summary"]).strip()

    return cand


# ---------------------------------------------------------------------------
# Individual File Parsers
# ---------------------------------------------------------------------------

def parse_spreadsheet(file_bytes: bytes, file_name: str, jd: Dict) -> List[Dict]:
    """Parse CSV or Excel files into a structured list of candidates."""
    try:
        if file_name.endswith('.csv'):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding='utf-8')
            except Exception:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding='latin-1')
        else:
            df = pd.read_excel(io.BytesIO(file_bytes))
    except Exception as e:
        logger.error(f"Error reading spreadsheet {file_name}: {e}")
        return []

    # Map column headers to canonical keys
    mapping = map_columns(df.columns)
    
    # If key columns are missing (e.g. name), check if we can fall back to mapping columns in order
    if "name" not in mapping.values():
        logger.warning(f"No 'name' column matched in {file_name}. Mapping first column to Name.")
        if len(df.columns) > 0:
            mapping[df.columns[0]] = "name"

    candidates = []
    for idx, row in df.iterrows():
        cand = {}
        for col, key in mapping.items():
            val = row[col]
            if pd.isna(val):
                val = None
            cand[key] = val

        if not cand.get("name"):
            continue

        cand = clean_candidate_fields(cand, jd, idx)
        candidates.append(cand)

    return candidates


def parse_pdf(file_bytes: bytes, file_name: str, jd: Dict) -> List[Dict]:
    """Extract text from PDF and parse candidate resume (AI or Rule-based)."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
    except Exception as e:
        logger.error(f"Failed to extract PDF text from {file_name}: {e}")
        return []

    # Check for Gemini API key
    api_key = _load_api_key()
    if api_key:
        try:
            logger.info(f"Using Gemini to parse resume: {file_name}")
            parsed = parse_pdf_resume_with_gemini(text, jd, api_key)
            if parsed and parsed.get("name"):
                # Fill placeholder ID
                parsed["id"] = f"CU_{hash(file_name) % 10000:04d}"
                parsed = clean_candidate_fields(parsed, jd, 0)
                return [parsed]
        except Exception as e:
            logger.warning(f"Gemini resume parsing failed for {file_name}: {e}. Falling back to rules.")

    # Fallback to local rule-based extractor adapting to the job description
    parsed = parse_pdf_resume_with_rules(text, file_name, jd)
    return [parsed]


def parse_pdf_resume_with_gemini(text: str, jd: Dict, api_key: str) -> Optional[Dict]:
    """Send resume text to Gemini for adaptive candidate profiling."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)

    # Context about JD
    jd_title = jd.get("title", "N/A")
    jd_req_skills = ", ".join(jd.get("required_skills", []))
    jd_pref_skills = ", ".join(jd.get("preferred_skills", []))
    jd_desc = jd.get("description", "")[:400]

    prompt = f"""You are an expert technical recruiter. Analyze the following candidate's resume text and extract their profile details as a JSON object.

THE SYSTEM REQUIRES YOU TO DYNAMICALLY ADAPT AND EVALUATE THIS CANDIDATE AGAINST THE FOLLOWING JOB DESCRIPTION:
- Job Title: {jd_title}
- Required Skills: {jd_req_skills}
- Preferred Skills: {jd_pref_skills}
- Description: {jd_desc}

INSTRUCTIONS:
1. Extract candidate fields cleanly.
2. Adapt candidate evaluations to this specific JD:
   - Identify candidate skills. Specifically, check if the candidate has any of the JD's required skills.
   - For `required_skills`: Output a JSON list of skills from the JD's required skills that the candidate has.
   - For `skills`: List all technical skills the candidate has.
   - For `skill_match_pct`: Estimate the percentage of JD required skills the candidate possesses (0 to 100).
   - For `technical_score`: Score the candidate's technical skills out of 10.0 based on their relevance and expertise for this role.
   - For `hiring_priority`: Set to 'Immediate' if they are a strong fit or immediately available; 'Standard' if normal; or 'Can Wait' if they are a weaker/passive fit.
   - For `final_status`: Suggest 'Selected' (exceptional fit), 'Shortlisted' (good fit), 'Under Review' (potential fit), or 'Pipeline' (moderate/weak fit).
   - For `remarks`: Provide a 1-sentence recruiter note detailing their suitability for this specific job.
   - For `summary`: A 1-2 sentence summary of their profile.
3. Return ONLY a valid JSON object matching this schema:
{{
  "name": "Candidate Full Name",
  "current_role": "Current Job Title",
  "years_experience": 5.0,
  "education": {{
     "degree": "B.Tech/M.Tech/MS/MBA/PhD",
     "field": "Field of study"
  }},
  "location_preference": "Preferred Location (e.g. Hyderabad, Pune, Remote)",
  "availability": "Immediate / 15 Days / 30 Days",
  "skills": ["Skill1", "Skill2"],
  "required_skills": ["SkillA", "SkillB"],
  "skill_match_pct": 85,
  "technical_score": 8.5,
  "certifications": ["Cert1", "Cert2"],
  "remarks": "Suitability note matching JD",
  "final_status": "Shortlisted",
  "summary": "1-2 sentence summary of candidate resume"
}}

RESUME TEXT:
{text}
"""
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=0.2,
            max_output_tokens=1024,
        ),
    )
    res_text = response.text

    # Extract JSON block
    match = re.search(r'\{.*\}', res_text, re.DOTALL)
    if match:
        return json.loads(match.group())
    else:
        return json.loads(res_text)


def parse_pdf_resume_with_rules(text: str, file_name: str, jd: Dict) -> Dict:
    """Extract candidate profile from text using rule heuristics (adaptive to JD)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    # 1. Infer Name
    name = "Candidate"
    # Look at first few lines for name
    for line in lines[:6]:
        if len(line) < 30 and not any(kw in line.lower() for kw in [
            "resume", "curriculum", "cv", "email", "phone", "profile", "education",
            "experience", "skills", "contact", "address", "about", "work", "page"
        ]):
            name = line
            break
    if name == "Candidate":
        # Fall back to file basename
        base = os.path.basename(file_name)
        name_part = os.path.splitext(base)[0]
        # Clean up separators
        name = re.sub(r'[_+\-\s]+', ' ', name_part).title()

    # 2. Years of Experience
    years = 0.0
    exp_matches = re.findall(r'(\d+(?:\.\d+)?)\+?\s*years?\s+(?:of\s+)?experience', text, re.IGNORECASE)
    if exp_matches:
        try:
            years = max(float(val) for val in exp_matches)
        except ValueError:
            pass
    else:
        # Check for work duration patterns e.g. "2018 - 2022" or "2018 to Present"
        date_patterns = [
            r'(?:20\d{2})\s*[-–—to]+\s*(?:20\d{2}|present|current|now)',
            r'(?:19\d{2})\s*[-–—to]+\s*(?:20\d{2}|present|current|now)'
        ]
        total_ranges = 0
        for pat in date_patterns:
            total_ranges += len(re.findall(pat, text, re.IGNORECASE))
        if total_ranges > 0:
            years = float(min(total_ranges * 2, 15)) # Rough estimate: 2 years per work duration
        else:
            years = 2.0 # default baseline

    # 3. Skills vocabulary match
    skills = []
    for skill in KNOWN_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text, re.IGNORECASE):
            skills.append(skill)

    # 4. Required skills matching active JD
    jd_req_skills = jd.get("required_skills", [])
    required_skills = []
    cand_skills_lower = {s.lower() for s in skills}
    for rs in jd_req_skills:
        if rs.lower() in cand_skills_lower:
            required_skills.append(rs)

    # 5. Location preference
    loc_pref = "Remote"
    loc_matches = ["hyderabad", "bengaluru", "bangalore", "pune", "delhi", "noida", "gurgaon", "mumbai", "chennai", "kolkata", "vizag", "kochi"]
    for loc in loc_matches:
        if loc in text.lower():
            loc_pref = loc.title()
            break

    # 6. Availability
    availability = "Immediate"
    if "15 days" in text.lower() or "15-day" in text.lower():
        availability = "15 Days"
    elif "30 days" in text.lower() or "1 month" in text.lower():
        availability = "30 Days"

    # 7. Education
    edu_deg = "B.Tech"
    edu_field = "Computer Science"
    for deg_kw in ["phd", "ph.d", "doctorate", "m.tech", "mtech", "ms ", "m.s.", "mba", "b.tech", "btech", "b.e.", "be ", "b.sc", "bsc"]:
        if deg_kw in text.lower():
            if deg_kw in ["phd", "ph.d", "doctorate"]:
                edu_deg = "PhD"
            elif deg_kw in ["m.tech", "mtech", "ms ", "m.s.", "mba"]:
                edu_deg = "Masters"
            break

    # 8. Certifications
    certs = []
    cert_keywords = ["aws certified", "microsoft certified", "google certified", "cisco", "pmp", "scrum master", "certified in"]
    for line in lines:
        if any(ckw in line.lower() for ckw in cert_keywords):
            certs.append(line[:50])

    # 9. Summary (first 300 chars of extracted text)
    clean_text = re.sub(r'\s+', ' ', text).strip()
    summary = clean_text[:200] + ("..." if len(clean_text) > 200 else "")

    cand = {
        "name": name,
        "current_role": "Software Engineer",
        "position_applied": jd.get("title", "Software Engineer"),
        "years_experience": years,
        "education": {"degree": edu_deg, "field": edu_field},
        "location_preference": loc_pref,
        "deployment_location": jd.get("deployment_location", "Bengaluru"),
        "availability": availability,
        "skills": skills,
        "required_skills": required_skills,
        "certifications": certs[:3],
        "remarks": f"Parsed resume containing {len(skills)} tech skills matching {len(required_skills)} required skills.",
        "summary": summary
    }

    # Helper function requires lines of text
    # Avoid unbound local variable error if text_lower is used
    return clean_candidate_fields(cand, jd, 0)


def parse_zip(file_bytes: bytes, jd: Dict) -> List[Dict]:
    """Extract CSV/Excel/PDF/JSON files from a ZIP archive and aggregate candidates."""
    candidates = []
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
            for file_info in z.infolist():
                if file_info.is_dir() or file_info.filename.startswith('__MACOSX') or os.path.basename(file_info.filename).startswith('.'):
                    continue

                name = file_info.filename
                ext = os.path.splitext(name)[1].lower()
                content = z.read(file_info.filename)

                if ext == '.pdf':
                    cands = parse_pdf(content, name, jd)
                    candidates.extend(cands)
                elif ext in ['.csv', '.xlsx', '.xls']:
                    cands = parse_spreadsheet(content, name, jd)
                    candidates.extend(cands)
                elif ext == '.json':
                    try:
                        data = json.loads(content.decode('utf-8'))
                        if isinstance(data, list):
                            for idx, item in enumerate(data):
                                item = clean_candidate_fields(item, jd, idx)
                                candidates.append(item)
                        elif isinstance(data, dict):
                            data = clean_candidate_fields(data, jd, 0)
                            candidates.append(data)
                    except Exception as e:
                        logger.error(f"Error parsing JSON {name} inside ZIP: {e}")
    except Exception as e:
        logger.error(f"Error opening ZIP archive: {e}")

    return candidates


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def parse_uploaded_file(file_name: str, file_bytes: bytes, jd: Dict) -> List[Dict]:
    """
    Parse uploaded files into candidate profiles.
    
    Parameters
    ----------
    file_name : str
        Name of the file (determines format).
    file_bytes : bytes
        Raw file payload.
    jd : dict
        Active Job Description (for alignment).
        
    Returns
    -------
    List[Dict] : List of parsed candidate profiles.
    """
    ext = os.path.splitext(file_name)[1].lower()
    
    if ext == '.pdf':
        return parse_pdf(file_bytes, file_name, jd)
    elif ext in ['.csv', '.xlsx', '.xls']:
        return parse_spreadsheet(file_bytes, file_name, jd)
    elif ext == '.zip':
        return parse_zip(file_bytes, jd)
    elif ext == '.json':
        try:
            data = json.loads(file_bytes.decode('utf-8'))
            if isinstance(data, list):
                return [clean_candidate_fields(item, jd, idx) for idx, item in enumerate(data)]
            elif isinstance(data, dict):
                return [clean_candidate_fields(data, jd, 0)]
        except Exception as e:
            logger.error(f"Error parsing uploaded JSON file: {e}")
            return []
    else:
        logger.warning(f"Unsupported file format: {ext}")
        return []
