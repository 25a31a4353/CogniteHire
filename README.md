# CogniteHire — Intelligent Candidate Ranking System

> **Submitted for India.Runs Hackathon 2026 — Track 1: Data & AI Challenge by Redrob AI × H2S**
> **Author:** Medicharla Shanmukheswara | B.Tech AI, Pragati Engineering College, Kakinada

---

## 🧠 What is CogniteHire?

CogniteHire is an AI-powered candidate ranking system that goes **far beyond keyword matching**. It combines a **skill knowledge graph**, **semantic sentence embeddings**, and **multi-signal profile analysis** to intelligently rank candidates for any job description. 

The system supports **real-time file uploading** (resumes, spreadsheets, directories) and automatically adapts candidate scoring to the active Job Description.

---

## 🏗️ Architecture

```
                     ┌─────────────────────────────────────────────────┐
                     │                  CogniteHire                     │
                     │          Intelligent Candidate Ranker            │
                     └──────────────────┬──────────────────────────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │                   INPUT LAYER                        │
              │   Edit Job Description (JSON) / Upload Files         │
              └────────┬───────────────────────────────┬────────────┘
                       │                               │
              ┌────────▼────────┐           ┌──────────▼──────────┐
              │   data_parser.py│           │   embedder.py        │
              │  CSV/Excel/PDF/ │           │  sentence-transformers│
              │  ZIP/JSON upload│           │  all-MiniLM-L6-v2   │
              └────────┬────────┘           └──────────┬──────────┘
                       │                               │
              ┌────────▼───────────────────────────────▼──────────┐
              │              candidate_scorer.py                    │
              │                                                     │
              │  ┌───────────┐ ┌──────────┐ ┌────────┐ ┌───────┐  │
              │  │ Semantic  │ │  Skill   │ │  Exp   │ │ Tech  │  │
              │  │ Similarity│ │  Graph   │ │  Match │ │ Score │  │
              │  │   20 pts  │ │  20 pts  │ │ 10 pts │ │ 15 pts│  │
              │  └───────────┘ └──────────┘ └────────┘ └───────┘  │
              │  + Skill Match 20 pts, Priority 10 pts, Avail 5 pts │
              └─────────────────────────┬───────────────────────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │                   skill_graph.py                    │
              │   NetworkX DiGraph · 66 nodes · 180+ edges          │
              │   Python→ML→Deep Learning→NLP→LLM→RAG              │
              │   Graph-hop matching: partial credit per hop        │
              └─────────────────────────┬──────────────────────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │                    ranker.py                        │
              │   Sort → Rank → Percentile → Explanation           │
              └─────────────────────────┬──────────────────────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │               llm_reranker.py (optional)            │
              │   Gemini 1.5-flash API → re-rank top 10             │
              │   Graceful fallback if no API key                   │
              └─────────────────────────┬──────────────────────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │                    OUTPUT                           │
              │   Console table · ranked_output.csv · Streamlit UI │
              └────────────────────────────────────────────────────┘
```

---

## 🕸️ How It Works — Knowledge Graph Skill Matching

The **skill knowledge graph** is what separates CogniteHire from basic TF-IDF matchers.

### The Problem with Keyword Matching

A traditional system would **reject** this candidate:

| JD Requires | Candidate Has | Keyword Match |
|-------------|---------------|---------------|
| NLP         | PyTorch       | ❌ 0%          |
| MLOps       | Docker        | ❌ 0%          |

**CogniteHire gives partial credit using graph paths:**

```
PyTorch ──(0.9)──► Deep Learning ──(0.85)──► NLP   ✅ 0.6 credit
Docker  ──(0.8)──► CI/CD         ──(0.85)──► MLOps ✅ 0.6 credit
```

### Graph Hop Formula

```
credit = HOP_CREDIT ^ num_hops
1-hop: 0.6^1 = 0.60
2-hop: 0.6^2 = 0.36
```

---

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run dependency validation
python validate_deps.py

# 3. Run default ranking pipeline (generates data/ranked_output.csv)
python main.py

# 4. Launch interactive dashboard
streamlit run app.py
```

### Optional — Gemini AI Re-Ranking & PDF Resume Extraction

```bash
cp .env.example .env
# Edit .env → add your GEMINI_API_KEY
# Get free key: https://makersuite.google.com/app/apikey
```

---

## 🗂️ Project Structure

```
cognitehire/
├── LICENSE                    # MIT License
├── README.md                  # Project Documentation
├── app.py                     # Streamlit dark-theme dashboard
├── main.py                    # CLI runner → ranked_output.csv
├── requirements.txt           # Package dependencies
├── validate_deps.py           # Dependency validation script
├── .env.example               # Environment variables template
├── data/
│   ├── job_description.json   # Default JD (Multi-Role Tech & Business)
│   ├── candidates.json        # Enriched list of 20 realistic candidates
│   └── ranked_output.csv      # Auto-generated CSV output
└── src/
    ├── __init__.py
    ├── candidate_scorer.py    # 7-signal weighted scoring engine
    ├── data_parser.py         # Multi-format candidate parser & JD adapter
    ├── embedder.py            # Semantic embedding (MiniLM + cosine sim)
    ├── jd_parser.py           # Regex-based JD structure extractor
    ├── llm_reranker.py        # Gemini API re-ranker (optional)
    ├── ranker.py              # Rank, percentile, explanation generator
    └── skill_graph.py         # NetworkX knowledge graph (66 skills)
```

---

## 🔬 Scoring Signals (100 Points Total)

| Signal | Max Points | Description |
|--------|-----------|-------------|
| 🧠 Semantic Similarity | 20 | Cosine similarity between candidate + JD embeddings |
| 🕸️ Skill Graph Match | 20 | Direct matches + graph-hop expanded matching |
| 📊 Skill Match % | 20 | Percentage of matching required skills from dataset |
| 🛠️ Technical Score | 15 | Technical score (normalized to 10 points scale) |
| 📅 Experience Match | 10 | Years vs. requirement (capped at 1.0 ratio) |
| 🔴 Hiring Priority | 10 | Immediate=10, Standard=6, Can Wait=3 |
| ⚡ Availability | 5 | Immediate=5, 15 Days=4, 20 Days=3, 30 Days=2 |

**Recommendation thresholds:**
- 🟢 **Strong Fit** — score ≥ 75
- 🟡 **Good Fit** — score ≥ 55
- 🔵 **Moderate Fit** — score ≥ 35
- 🔴 **Weak Fit** — score < 35

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.10+ |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Knowledge Graph | NetworkX 3.1 |
| Document Parsing | PyPDF, Openpyxl |
| ML / Math | scikit-learn, numpy, pandas |
| Dashboard | Streamlit 1.28 + Plotly |
| LLM Re-ranking | Google Gemini API (gemini-1.5-flash) |
| Config | python-dotenv |

---

## 🚀 Dashboard Features

- **Real-Time Data Upload:** Upload spreadsheet files (CSV/Excel), PDF resumes, ZIP directories, or JSON files.
- **Dynamic JD Adaptation:** The candidate's matching skills, scores, priority, availability, and remarks adapt to whichever job description you edit or paste.
- **Dark glassmorphism theme** with gradient accents.
- **Interactive Metric cards**: Total, Top Score, Avg Score, Strong Fits.
- **Live charts**: Score distribution bar chart and recommendation pie chart.
- **Expandable candidate cards** with Plotly score breakdown, education, and certification details.
- **Interactive filters** by recommendation, hiring priority, and minimum score slider.
- **CSV download** button for saving the ranked output.

---

## 📁 Output CSV Columns

The output CSV (`data/ranked_output.csv`) is generated with the following fields:
- `rank`, `candidate_id`, `candidate_name`, `position_applied`, `hiring_priority`, `current_role`, `years_experience`
- `overall_score`, `semantic_score`, `skill_graph_score`, `skill_match_pct_score`, `technical_score_pts`, `experience_score`, `priority_score`, `availability_score`
- `skill_match_pct`, `technical_score`, `availability`, `location_preference`, `deployment_location`, `location_match`
- `key_strengths`, `skill_gaps`, `remarks`, `final_status`, `recommendation`, `explanation`

---

## 🔮 Why CogniteHire Beats Traditional Systems

| Feature | TF-IDF/Keyword | CogniteHire |
|---------|---------------|-------------|
| Skill matching | Exact string match | Graph-expanded (PyTorch → NLP) |
| Semantic understanding | None | Sentence transformers |
| Experience handling | Binary | Graduated ratio scoring |
| Multi-Format Uploads | None | Spreadsheets, resumes (PDFs), and ZIP directories |
| Explainability | Black box | Per-signal breakdown + explanation |
| LLM enhancement | None | Gemini re-ranking & PDF parsing |

---

*CogniteHire — India.Runs Hackathon 2026 | Track 1: Data & AI Challenge by Redrob AI × H2S*
*Submitted by Medicharla Shanmukheswara | B.Tech AI, Pragati Engineering College, Kakinada*
