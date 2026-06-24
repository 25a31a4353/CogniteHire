"""
app.py — CogniteHire Streamlit Dashboard
=========================================
Dark-theme interactive dashboard with priority badges, status chips,
location matching, technical scores, and 7-signal score breakdown.
"""

from __future__ import annotations
import json
import sys
import io
import csv
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from src.jd_parser import parse_jd, refine_jd_locally, refine_jd_with_gemini
from src.embedder import batch_compute_similarities
from src.candidate_scorer import score_all_candidates
from src.ranker import rank_candidates, compute_summary_stats
from src.llm_reranker import llm_rerank
from src.data_parser import parse_uploaded_file

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="CogniteHire — AI Candidate Ranker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0d0f1a 0%, #111827 50%, #0f172a 100%); color: #e2e8f0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #1e293b 100%); border-right: 1px solid #334155; }
.hero-title { font-size: 2.8rem; font-weight: 800; background: linear-gradient(90deg, #818cf8, #c084fc, #f472b6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; margin-bottom: 0.2rem; }
.hero-subtitle { font-size: 1rem; color: #94a3b8; margin-bottom: 2rem; }
.metric-card { background: linear-gradient(135deg, #1e293b, #0f172a); border: 1px solid #334155; border-radius: 16px; padding: 1.2rem 1.5rem; text-align: center; transition: transform 0.2s, box-shadow 0.2s; }
.metric-card:hover { transform: translateY(-3px); box-shadow: 0 12px 30px rgba(129,140,248,0.15); }
.metric-value { font-size: 2.5rem; font-weight: 800; background: linear-gradient(90deg, #818cf8, #c084fc); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
.metric-label { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.2rem; }
.score-pill { display: inline-block; padding: 0.2rem 0.8rem; border-radius: 999px; font-size: 0.85rem; font-weight: 600; }
.score-strong { background: rgba(16,185,129,0.2); color: #34d399; }
.score-good   { background: rgba(245,158,11,0.2); color: #fbbf24; }
.score-moderate { background: rgba(99,102,241,0.2); color: #a5b4fc; }
.score-weak   { background: rgba(239,68,68,0.2); color: #f87171; }
.tag { display: inline-block; background: rgba(129,140,248,0.15); color: #a5b4fc; border: 1px solid rgba(129,140,248,0.3); padding: 0.15rem 0.6rem; border-radius: 999px; font-size: 0.75rem; margin: 0.1rem; }
.gap-tag { background: rgba(239,68,68,0.1); color: #fca5a5; border-color: rgba(239,68,68,0.3); }
.section-header { font-size: 1.3rem; font-weight: 700; color: #e2e8f0; margin: 2rem 0 1rem 0; padding-bottom: 0.5rem; border-bottom: 1px solid #334155; }
.stButton > button { background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; color: white !important; border: none !important; border-radius: 10px !important; padding: 0.6rem 1.5rem !important; font-weight: 600 !important; font-size: 0.95rem !important; transition: all 0.2s !important; width: 100%; }
.stButton > button:hover { transform: translateY(-1px) !important; box-shadow: 0 8px 20px rgba(99,102,241,0.4) !important; }
.stTextArea textarea { background: #1e293b !important; color: #e2e8f0 !important; border: 1px solid #334155 !important; border-radius: 10px !important; font-size: 0.85rem !important; }
hr { border-color: #334155; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_default_jd() -> dict:
    p = BASE_DIR / "data" / "job_description.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


@st.cache_data
def load_candidates() -> list:
    p = BASE_DIR / "data" / "candidates.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else []


@st.cache_data(show_spinner=False)
def run_ranking_pipeline(jd_json_str: str, candidates_json_str: str = None) -> list:
    jd_raw = json.loads(jd_json_str)
    if candidates_json_str:
        candidates = json.loads(candidates_json_str)
    else:
        candidates = load_candidates()
    jd = parse_jd(jd_raw)
    similarities = batch_compute_similarities(candidates, jd)
    scored = score_all_candidates(candidates, jd, semantic_similarities=similarities)
    ranked = rank_candidates(scored)
    ranked = llm_rerank(ranked, jd)
    return ranked


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def recommendation_class(rec: str) -> str:
    return {"Strong Fit": "strong", "Good Fit": "good",
            "Moderate Fit": "moderate", "Weak Fit": "weak"}.get(rec, "moderate")


def score_color(score: float) -> str:
    if score >= 75: return "#10b981"
    elif score >= 55: return "#f59e0b"
    elif score >= 35: return "#6366f1"
    else: return "#ef4444"


def rank_emoji(rank: int) -> str:
    return {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")


def render_metric_cards(stats: dict):
    col1, col2, col3, col4 = st.columns(4)
    for col, value, label, icon in [
        (col1, stats["total_candidates"], "Total Candidates", "👥"),
        (col2, f"{stats['top_score']:.1f}", "Top Score", "🏆"),
        (col3, f"{stats['avg_score']:.1f}", "Avg Score", "📊"),
        (col4, stats["strong_fits"], "Strong Fits", "⭐"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:1.8rem">{icon}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)


def render_score_breakdown_chart(candidate: dict) -> go.Figure:
    """7-signal horizontal bar chart."""
    breakdown = candidate.get("score_breakdown", {})
    config = [
        ("semantic_score",        "Semantic Match",    20, "#818cf8"),
        ("skill_score",           "Skill Graph Match", 20, "#c084fc"),
        ("skill_match_pct_score", "Skill Match %",     20, "#f472b6"),
        ("technical_score_pts",   "Technical Score",   15, "#fb923c"),
        ("experience_score",      "Experience",        10, "#34d399"),
        ("priority_score",        "Hiring Priority",   10, "#38bdf8"),
        ("availability_score",    "Availability",       5, "#a78bfa"),
    ]
    keys   = [c[0] for c in config]
    names  = [c[1] for c in config]
    maxs   = [c[2] for c in config]
    colors = [c[3] for c in config]
    actual = [breakdown.get(k, 0) for k in keys]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=maxs, orientation="h",
        marker_color="rgba(255,255,255,0.05)",
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Bar(
        y=names, x=actual, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{a:.1f}/{m}" for a, m in zip(actual, maxs)],
        textposition="outside",
        textfont=dict(color="#e2e8f0", size=11),
        hovertemplate="%{y}: %{x:.1f} pts<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(
        barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=10, r=70, t=10, b=10),
        xaxis=dict(range=[0, 23], showgrid=False, zeroline=False,
                   tickfont=dict(color="#64748b")),
        yaxis=dict(tickfont=dict(color="#94a3b8", size=11),
                   gridcolor="rgba(255,255,255,0.03)"),
        font=dict(family="Inter"),
    )
    return fig


def render_candidate_card(candidate: dict, index: int):
    """Render one candidate as an expandable card with full enriched data."""
    rank        = candidate.get("rank", index + 1)
    name        = candidate.get("name", "Unknown")
    role        = candidate.get("current_role", "")
    position    = candidate.get("position_applied", role)
    years       = candidate.get("years_experience", 0)
    score       = candidate.get("overall_score", 0)
    rec         = candidate.get("recommendation", "Moderate Fit")
    strengths   = candidate.get("key_strengths", [])
    gaps        = candidate.get("gaps", [])
    explanation = candidate.get("explanation", "")
    percentile  = candidate.get("percentile", 0)
    llm_note    = candidate.get("llm_justification", "")

    # Enriched dataset fields
    hiring_priority  = candidate.get("hiring_priority", "Standard")
    final_status     = candidate.get("final_status", "")
    skill_match_pct  = candidate.get("skill_match_pct", 0)
    technical_score  = candidate.get("technical_score", 0)
    availability     = candidate.get("availability", "")
    location_pref    = candidate.get("location_preference", "")
    deploy_loc       = candidate.get("deployment_location", "")
    location_match   = candidate.get("location_match", False)
    remarks          = candidate.get("remarks", "")
    cand_id          = candidate.get("id", "")
    edu              = candidate.get("education", {})
    certs            = candidate.get("certifications", [])
    skills_all       = candidate.get("skills", [])

    rec_cls   = recommendation_class(rec)
    score_cls = f"score-{rec_cls}"

    # Priority badge colours
    PRI = {
        "Immediate": ("#ef4444", "rgba(239,68,68,0.15)", "🔴"),
        "Standard":  ("#f59e0b", "rgba(245,158,11,0.15)", "🟡"),
        "Can Wait":  ("#10b981", "rgba(16,185,129,0.15)", "🟢"),
    }
    pri_color, pri_bg, pri_dot = PRI.get(hiring_priority, ("#94a3b8", "rgba(148,163,184,0.1)", "⚪"))

    # Status badge colours
    STA = {
        "Selected":     ("#10b981", "rgba(16,185,129,0.15)"),
        "Shortlisted":  ("#818cf8", "rgba(129,140,248,0.15)"),
        "Under Review": ("#f59e0b", "rgba(245,158,11,0.15)"),
        "Pipeline":     ("#64748b", "rgba(100,116,139,0.1)"),
    }
    st_color, st_bg = STA.get(final_status, ("#64748b", "rgba(100,116,139,0.1)"))

    strength_tags = "".join(f'<span class="tag">{s}</span>' for s in strengths)
    gap_tags      = "".join(f'<span class="tag gap-tag">&#9888; {g}</span>' for g in gaps[:4])
    loc_icon      = "✅" if location_match else "📍"
    loc_note      = f"{location_pref} → {deploy_loc}" + (" (match)" if location_match else "")
    edu_str       = (f"{edu.get('degree','')} in {edu.get('field','')}"
                     if isinstance(edu, dict) else str(edu))

    label = f"{rank_emoji(rank)}  {name} — {position} ({years}yr)"
    with st.expander(label, expanded=(rank <= 3)):
        col_main, col_chart = st.columns([1.2, 1])

        with col_main:
            # ── Badge row ──────────────────────────────────────────────────
            st.markdown(f"""
<div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.8rem;">
  <span style="padding:0.2rem 0.7rem;border-radius:999px;font-size:0.78rem;font-weight:600;
       background:{pri_bg};color:{pri_color};border:1px solid {pri_color}40;">
    {pri_dot} {hiring_priority} Hire
  </span>
  <span style="padding:0.2rem 0.7rem;border-radius:999px;font-size:0.78rem;font-weight:600;
       background:{st_bg};color:{st_color};border:1px solid {st_color}40;">
    {final_status}
  </span>
  <span class="score-pill {score_cls}">{score:.1f}/100 · {rec}</span>
  <span style="color:#64748b;font-size:0.8rem;padding:0.2rem 0.5rem;">
    {percentile}th percentile
  </span>
</div>
""", unsafe_allow_html=True)

            # ── Stats mini-cards ───────────────────────────────────────────
            st.markdown(f"""
<div style="display:flex;gap:0.8rem;margin-bottom:0.8rem;flex-wrap:wrap;">
  <div style="text-align:center;padding:0.4rem 0.8rem;background:rgba(129,140,248,0.08);
       border-radius:8px;border:1px solid rgba(129,140,248,0.2);">
    <div style="font-size:1.2rem;font-weight:700;color:#818cf8;">{skill_match_pct}%</div>
    <div style="font-size:0.7rem;color:#64748b;">Skill Match</div>
  </div>
  <div style="text-align:center;padding:0.4rem 0.8rem;background:rgba(192,132,252,0.08);
       border-radius:8px;border:1px solid rgba(192,132,252,0.2);">
    <div style="font-size:1.2rem;font-weight:700;color:#c084fc;">{technical_score}/10</div>
    <div style="font-size:0.7rem;color:#64748b;">Tech Score</div>
  </div>
  <div style="text-align:center;padding:0.4rem 0.8rem;background:rgba(52,211,153,0.08);
       border-radius:8px;border:1px solid rgba(52,211,153,0.2);">
    <div style="font-size:1.1rem;font-weight:700;color:#34d399;">{availability}</div>
    <div style="font-size:0.7rem;color:#64748b;">Available</div>
  </div>
  <div style="text-align:center;padding:0.4rem 0.8rem;background:rgba(56,189,248,0.08);
       border-radius:8px;border:1px solid rgba(56,189,248,0.2);">
    <div style="font-size:0.85rem;font-weight:600;color:#38bdf8;">{loc_icon} {loc_note}</div>
    <div style="font-size:0.7rem;color:#64748b;">Location</div>
  </div>
</div>
""", unsafe_allow_html=True)

            # ── Explanation ───────────────────────────────────────────────
            if explanation:
                st.markdown(
                    f"<p style='color:#94a3b8;font-size:0.85rem;font-style:italic;"
                    f"margin-bottom:0.6rem;'>{explanation}</p>",
                    unsafe_allow_html=True,
                )

            # ── Recruiter note ────────────────────────────────────────────
            if remarks:
                st.markdown(f"""
<div style="padding:0.4rem 0.8rem;background:rgba(245,158,11,0.08);
     border-radius:8px;border-left:3px solid #f59e0b;margin-bottom:0.6rem;">
  <span style="font-size:0.78rem;color:#f59e0b;font-weight:600;">📝 Recruiter Note: </span>
  <span style="color:#fcd34d;font-size:0.85rem;">{remarks}</span>
</div>
""", unsafe_allow_html=True)

            if strengths:
                st.markdown(f"**✅ Key Strengths:** {strength_tags}", unsafe_allow_html=True)
            if gaps:
                st.markdown(f"**❌ Skill Gaps:** {gap_tags}", unsafe_allow_html=True)

            if llm_note:
                st.markdown(f"""
<div style="margin-top:0.8rem;padding:0.6rem 1rem;background:rgba(129,140,248,0.1);
     border-radius:8px;border-left:3px solid #818cf8;">
  <span style="font-size:0.78rem;color:#818cf8;font-weight:600;">🤖 Gemini AI Insight</span><br>
  <span style="color:#c7d2fe;font-size:0.85rem;">{llm_note}</span>
</div>
""", unsafe_allow_html=True)

        with col_chart:
            fig = render_score_breakdown_chart(candidate)
            st.plotly_chart(fig, use_container_width=True, key=f"chart_{rank}_{name}")

        # ── Detail row ─────────────────────────────────────────────────────
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"**🎓 Education**\n\n{edu_str}")
            if cand_id:
                st.markdown(
                    f"<span style='color:#475569;font-size:0.75rem;'>ID: {cand_id}</span>",
                    unsafe_allow_html=True,
                )
        with c2:
            st.markdown(
                "**🛠 Skills**\n\n" + " ".join(
                    f'<span class="tag">{s}</span>' for s in skills_all
                ),
                unsafe_allow_html=True,
            )
        with c3:
            if certs:
                st.markdown("**📜 Certifications**")
                for cert in certs[:3]:
                    st.markdown(f"- {cert}")


def candidates_to_csv_bytes(ranked: list) -> bytes:
    """Convert ranked list to CSV bytes for download."""
    out = io.StringIO()
    fieldnames = [
        "rank", "candidate_id", "candidate_name", "position_applied",
        "hiring_priority", "current_role", "years_experience",
        "overall_score", "semantic_score", "skill_graph_score",
        "skill_match_pct_score", "technical_score_pts",
        "experience_score", "priority_score", "availability_score",
        "skill_match_pct", "technical_score", "availability",
        "location_preference", "deployment_location", "location_match",
        "key_strengths", "skill_gaps", "remarks", "final_status",
        "recommendation", "explanation",
    ]
    w = csv.DictWriter(out, fieldnames=fieldnames)
    w.writeheader()
    for c in ranked:
        bd = c.get("score_breakdown", {})
        w.writerow({
            "rank":                  c.get("rank"),
            "candidate_id":          c.get("id", ""),
            "candidate_name":        c.get("name", ""),
            "position_applied":      c.get("position_applied", c.get("current_role", "")),
            "hiring_priority":       c.get("hiring_priority", ""),
            "current_role":          c.get("current_role", ""),
            "years_experience":      c.get("years_experience", 0),
            "overall_score":         round(c.get("overall_score", 0), 2),
            "semantic_score":        round(bd.get("semantic_score", 0), 2),
            "skill_graph_score":     round(bd.get("skill_score", 0), 2),
            "skill_match_pct_score": round(bd.get("skill_match_pct_score", 0), 2),
            "technical_score_pts":   round(bd.get("technical_score_pts", 0), 2),
            "experience_score":      round(bd.get("experience_score", 0), 2),
            "priority_score":        round(bd.get("priority_score", 0), 2),
            "availability_score":    round(bd.get("availability_score", 0), 2),
            "skill_match_pct":       c.get("skill_match_pct", 0),
            "technical_score":       c.get("technical_score", 0),
            "availability":          c.get("availability", ""),
            "location_preference":   c.get("location_preference", ""),
            "deployment_location":   c.get("deployment_location", ""),
            "location_match":        c.get("location_match", False),
            "key_strengths":         " | ".join(c.get("key_strengths", [])),
            "skill_gaps":            " | ".join(c.get("gaps", [])),
            "remarks":               c.get("remarks", ""),
            "final_status":          c.get("final_status", ""),
            "recommendation":        c.get("recommendation", ""),
            "explanation":           c.get("explanation", ""),
        })
    return out.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    if "active_jd" not in st.session_state:
        st.session_state["active_jd"] = load_default_jd()
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
<div style="text-align:center;padding:1rem 0 0.5rem 0;">
  <div style="font-size:2.5rem;">🧠</div>
  <div style="font-size:1.3rem;font-weight:800;background:linear-gradient(90deg,#818cf8,#c084fc);
       -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">
    CogniteHire
  </div>
  <div style="font-size:0.75rem;color:#64748b;margin-top:0.2rem;">
    Intelligent Candidate Ranking System
  </div>
  <hr style="border-color:#334155;margin:1rem 0;">
  <div style="font-size:0.7rem;color:#475569;">Knowledge Graph + Semantic AI</div>
</div>
""", unsafe_allow_html=True)

        st.markdown("### 📋 Active Job Profile")
        active_jd = st.session_state["active_jd"]

        req_skills_str = ", ".join(active_jd.get("required_skills", [])) if active_jd.get("required_skills") else "None"
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.03);border:1px solid #334155;border-radius:10px;padding:0.75rem;margin-bottom:1rem;">
          <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;">Role Title</div>
          <div style="font-size:0.95rem;font-weight:700;color:#818cf8;margin-bottom:0.4rem;">{active_jd.get('title', 'N/A')}</div>
          <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;">Required Skills</div>
          <div style="font-size:0.8rem;color:#e2e8f0;font-weight:500;margin-bottom:0.4rem;word-wrap:break-word;">{req_skills_str}</div>
          <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;">Experience Required</div>
          <div style="font-size:0.8rem;color:#e2e8f0;font-weight:500;">{active_jd.get('min_experience_years', 0)} years</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 💬 JD Chatspace")
        chat_html = ""
        for speaker, msg in st.session_state["chat_history"][-3:]:
            if speaker == "User":
                chat_html += f'<div style="margin-bottom:0.4rem;font-size:0.78rem;"><strong>👤 You:</strong> {msg}</div>'
            else:
                chat_html += f'<div style="margin-bottom:0.4rem;font-size:0.78rem;color:#a5b4fc;"><strong>🤖 AI:</strong> {msg}</div>'

        if chat_html:
            st.markdown(f"""
            <div style="background:rgba(15,23,42,0.6);border:1px solid #1e293b;border-radius:8px;padding:0.5rem 0.75rem;margin-bottom:0.75rem;max-height:150px;overflow-y:auto;">
              {chat_html}
            </div>
            """, unsafe_allow_html=True)

        chat_msg = st.text_input("Type to refine Job Description:", placeholder="e.g. 'require AWS' or 'Python dev'", key="chat_input")
        send_col, reset_col = st.columns([1, 1])

        with send_col:
            send_chat = st.button("Send 💬", key="send_chat_btn")
        with reset_col:
            reset_jd = st.button("Reset 🔄", key="reset_jd_btn")

        if (send_chat or chat_msg) and chat_msg:
            prompt = chat_msg.strip()
            from src.llm_reranker import _load_api_key
            api_key = _load_api_key()

            updated_jd = None
            if api_key:
                try:
                    with st.spinner("AI understanding..."):
                        updated_jd = refine_jd_with_gemini(st.session_state["active_jd"], prompt, api_key)
                except Exception:
                    pass

            if updated_jd is None:
                updated_jd = refine_jd_locally(st.session_state["active_jd"], prompt)

            st.session_state["active_jd"] = updated_jd
            st.session_state["chat_history"].append(("User", prompt))
            st.session_state["chat_history"].append(("AI", f"Updated JD details for **{updated_jd.get('title')}**."))
            st.rerun()

        if reset_jd:
            st.session_state["active_jd"] = load_default_jd()
            st.session_state["chat_history"] = []
            st.rerun()

        st.markdown("---")
        st.markdown("### 📤 Upload Candidate Data")
        uploaded_files = st.file_uploader(
            "Upload CSV, Excel, PDF resumes, ZIP, or JSON",
            type=["csv", "xlsx", "xls", "pdf", "zip", "json"],
            accept_multiple_files=True,
            key="candidate_uploader",
        )

        if uploaded_files:
            current_upload_keys = [f"{f.name}_{f.size}" for f in uploaded_files]
            last_upload_keys = st.session_state.get("last_upload_keys", [])

            if current_upload_keys != last_upload_keys:
                all_candidates = []
                parsed_jd = st.session_state["active_jd"]

                with st.spinner("Processing uploaded files..."):
                    for f in uploaded_files:
                        file_bytes = f.read()
                        cands = parse_uploaded_file(f.name, file_bytes, parsed_jd)
                        all_candidates.extend(cands)

                if all_candidates:
                    st.session_state["uploaded_candidates"] = all_candidates
                    st.session_state["last_upload_keys"] = current_upload_keys
                    st.toast(f"🎉 Successfully loaded {len(all_candidates)} candidates!", icon="✅")
                    st.session_state.pop("ranked_data", None)
        else:
            if "uploaded_candidates" in st.session_state:
                st.session_state.pop("uploaded_candidates", None)
                st.session_state.pop("last_upload_keys", None)
                st.session_state.pop("ranked_data", None)

        st.markdown("---")
        rank_clicked = st.button("🚀 Rank Candidates", key="rank_btn", type="primary")

        st.markdown("""
<div style="margin-top:2rem;padding:0.8rem;background:rgba(129,140,248,0.08);
     border-radius:10px;border:1px solid rgba(129,140,248,0.2);">
  <div style="font-size:0.75rem;color:#818cf8;font-weight:600;">🏆 HACKATHON INFO</div>
  <div style="font-size:0.72rem;color:#64748b;margin-top:0.3rem;line-height:1.5;">
    India.Runs Hackathon 2026<br>Track 1: Data &amp; AI Challenge<br>
    by Redrob AI × H2S<br><br>
    Author: Medicharla Shanmukheswara<br>B.Tech AI · Pragati Engineering College
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Main area ─────────────────────────────────────────────────────────────
    st.markdown("""
<div style="padding:1rem 0 0 0;">
  <div class="hero-title">CogniteHire</div>
  <div class="hero-subtitle">
    AI-Powered Candidate Ranking · Knowledge Graph + Semantic Embeddings + Behavioral Analysis
  </div>
</div>
""", unsafe_allow_html=True)

    # Info pills
    cols = st.columns(4)
    pills = [
        ("🕸️", "60+ Skill Graph Nodes"),
        ("🧠", "Semantic Embeddings"),
        ("⚖️", "7-Signal Scoring"),
        ("🤖", "Gemini Re-Ranking"),
    ]
    for col, (icon, text) in zip(cols, pills):
        with col:
            st.markdown(f"""
<div style="text-align:center;padding:0.5rem;background:rgba(129,140,248,0.07);
     border-radius:10px;border:1px solid rgba(129,140,248,0.15);">
  <div style="font-size:1.3rem;">{icon}</div>
  <div style="font-size:0.75rem;color:#94a3b8;">{text}</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if "uploaded_candidates" in st.session_state:
        num_cands = len(st.session_state["uploaded_candidates"])
        st.markdown(f"""
        <div style="padding:0.75rem 1.25rem;background:rgba(16,185,129,0.1);
             border:1px solid rgba(16,185,129,0.3);border-radius:12px;margin-bottom:1.5rem;">
          <span style="color:#34d399;font-weight:600;">📁 Upload Active:</span> 
          Using <strong>{num_cands}</strong> custom candidates from your uploaded files instead of the default dataset.
        </div>
        """, unsafe_allow_html=True)

    # ── Ranking output ────────────────────────────────────────────────────────
    if rank_clicked or st.session_state.get("ranked_data"):
        if rank_clicked:
            jd_raw = st.session_state["active_jd"]
            with st.spinner("🧠 Running AI ranking pipeline..."):
                if "uploaded_candidates" in st.session_state:
                    cands_json = json.dumps(st.session_state["uploaded_candidates"])
                    ranked = run_ranking_pipeline(json.dumps(jd_raw), candidates_json_str=cands_json)
                else:
                    ranked = run_ranking_pipeline(json.dumps(jd_raw))
                st.session_state["ranked_data"] = ranked
        else:
            ranked = st.session_state["ranked_data"]

        stats = compute_summary_stats(ranked)

        # Metric cards
        st.markdown('<div class="section-header">📊 Overview</div>', unsafe_allow_html=True)
        render_metric_cards(stats)

        # Priority breakdown pills
        priority_counts = {"Immediate": 0, "Standard": 0, "Can Wait": 0}
        for c in ranked:
            p = c.get("hiring_priority", "Standard")
            if p in priority_counts:
                priority_counts[p] += 1

        st.markdown("<br>", unsafe_allow_html=True)
        pc1, pc2, pc3 = st.columns(3)
        for col, (label, count, color, emoji) in zip(
            [pc1, pc2, pc3],
            [("Immediate", priority_counts["Immediate"], "#ef4444", "🔴"),
             ("Standard",  priority_counts["Standard"],  "#f59e0b", "🟡"),
             ("Can Wait",  priority_counts["Can Wait"],  "#10b981", "🟢")],
        ):
            with col:
                st.markdown(f"""
<div style="text-align:center;padding:0.7rem;background:rgba(30,41,59,0.8);
     border-radius:12px;border:1px solid {color}40;">
  <div style="font-size:1.5rem;font-weight:800;color:{color};">{count}</div>
  <div style="font-size:0.8rem;color:#94a3b8;">{emoji} {label} Hires</div>
</div>
""", unsafe_allow_html=True)

        # Charts
        st.markdown('<div class="section-header">📈 Score Distribution</div>', unsafe_allow_html=True)
        col_dist, col_rec = st.columns([2, 1])

        with col_dist:
            scores = [c.get("overall_score", 0) for c in ranked]
            names  = [c.get("name", "") for c in ranked]
            fig_dist = go.Figure(go.Bar(
                x=names, y=scores,
                marker_color=[score_color(s) for s in scores],
                text=[f"{s:.1f}" for s in scores],
                textposition="outside",
                textfont=dict(color="#e2e8f0", size=10),
                hovertemplate="%{x}: %{y:.1f} pts<extra></extra>",
            ))
            fig_dist.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=280, margin=dict(l=10, r=10, t=20, b=70),
                xaxis=dict(tickangle=-40, tickfont=dict(color="#64748b", size=9)),
                yaxis=dict(range=[0, 105], tickfont=dict(color="#64748b"),
                           gridcolor="rgba(255,255,255,0.05)"),
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_dist, use_container_width=True, key="dist_chart")

        with col_rec:
            rec_counts = {
                "Strong Fit": stats["strong_fits"],
                "Good Fit":   stats["good_fits"],
                "Moderate Fit": stats["moderate_fits"],
                "Weak Fit":   stats["weak_fits"],
            }
            fig_pie = go.Figure(go.Pie(
                labels=list(rec_counts.keys()),
                values=list(rec_counts.values()),
                marker=dict(colors=["#10b981", "#f59e0b", "#6366f1", "#ef4444"]),
                hole=0.55,
                textfont=dict(color="#e2e8f0"),
            ))
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", height=280,
                margin=dict(l=10, r=10, t=10, b=10),
                legend=dict(font=dict(color="#94a3b8")),
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_pie, use_container_width=True, key="pie_chart")

        # Candidate list with filters
        st.markdown('<div class="section-header">🏆 Ranked Candidates</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            filter_rec = st.multiselect(
                "Filter by recommendation:",
                ["Strong Fit", "Good Fit", "Moderate Fit", "Weak Fit"],
                default=["Strong Fit", "Good Fit", "Moderate Fit", "Weak Fit"],
                key="rec_filter",
            )
        with f2:
            filter_priority = st.multiselect(
                "Hiring priority:",
                ["Immediate", "Standard", "Can Wait"],
                default=["Immediate", "Standard", "Can Wait"],
                key="pri_filter",
            )
        with f3:
            min_score = st.slider("Min score:", 0, 100, 0, key="score_filter")

        filtered = [
            c for c in ranked
            if c.get("recommendation", "") in filter_rec
            and c.get("hiring_priority", "") in filter_priority
            and c.get("overall_score", 0) >= min_score
        ]

        st.markdown(
            f"<p style='color:#64748b;font-size:0.85rem;'>"
            f"Showing {len(filtered)} of {len(ranked)} candidates</p>",
            unsafe_allow_html=True,
        )

        for i, candidate in enumerate(filtered):
            render_candidate_card(candidate, i)

        # Download button
        st.markdown("---")
        csv_bytes = candidates_to_csv_bytes(ranked)
        st.download_button(
            label="⬇️  Download ranked_output.csv",
            data=csv_bytes,
            file_name="ranked_output.csv",
            mime="text/csv",
            key="download_btn",
        )

    else:
        # Welcome state
        st.markdown("""
<div style="text-align:center;padding:4rem 2rem;
     background:linear-gradient(135deg,rgba(99,102,241,0.05),rgba(168,85,247,0.05));
     border:1px dashed #334155;border-radius:20px;margin-top:2rem;">
  <div style="font-size:4rem;margin-bottom:1rem;">🧠</div>
  <div style="font-size:1.5rem;font-weight:700;color:#e2e8f0;margin-bottom:0.5rem;">
    Ready to Rank Candidates
  </div>
  <div style="color:#64748b;font-size:0.95rem;max-width:500px;margin:0 auto;">
    Keep the default JD or paste your own, then click
    <strong style="color:#818cf8;">🚀 Rank Candidates</strong>.
  </div>
  <div style="margin-top:2rem;display:flex;gap:1rem;justify-content:center;flex-wrap:wrap;">
    <div style="padding:0.5rem 1.2rem;background:rgba(129,140,248,0.1);border-radius:999px;
         border:1px solid rgba(129,140,248,0.3);color:#a5b4fc;font-size:0.8rem;">
      🕸️ Knowledge Graph Skill Expansion
    </div>
    <div style="padding:0.5rem 1.2rem;background:rgba(192,132,252,0.1);border-radius:999px;
         border:1px solid rgba(192,132,252,0.3);color:#d8b4fe;font-size:0.8rem;">
      🔴🟡🟢 Hiring Priority Signals
    </div>
    <div style="padding:0.5rem 1.2rem;background:rgba(244,114,182,0.1);border-radius:999px;
         border:1px solid rgba(244,114,182,0.3);color:#f9a8d4;font-size:0.8rem;">
      📊 7-Signal Scoring Engine
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
