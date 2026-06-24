"""
skill_graph.py — CogniteHire Knowledge Graph
============================================
A NetworkX directed graph of 60+ tech skills with weighted relationships.
Enables graph-expanded skill matching: if a JD requires "NLP" and a candidate
has "PyTorch", the graph path PyTorch → Deep Learning → NLP gives partial credit.
"""

import networkx as nx
from typing import List, Tuple, Dict, Optional


# ---------------------------------------------------------------------------
# Graph Construction
# ---------------------------------------------------------------------------

def build_skill_graph() -> nx.DiGraph:
    """Build and return the skill knowledge graph."""
    G = nx.DiGraph()

    # ── Nodes (skills) ──────────────────────────────────────────────────────
    skills = [
        # Programming Languages
        "Python", "Java", "JavaScript", "TypeScript", "C++", "Go", "Rust",
        # Web / Backend Frameworks
        "React", "Node.js", "FastAPI", "Flask", "Django", "Spring Boot",
        "Express.js", "Next.js", "Vue.js",
        # Databases
        "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Cassandra",
        "Elasticsearch",
        # Cloud & DevOps
        "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Terraform",
        "Ansible", "CI/CD", "GitHub Actions", "Linux", "Git",
        # ML / AI Core
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
        "PyTorch", "TensorFlow", "Keras", "Scikit-learn",
        # Data Science
        "Pandas", "NumPy", "Statistics", "Linear Algebra", "Probability",
        "Data Science", "Power BI", "Tableau",
        # LLM / GenAI
        "LLM", "RAG", "Vector Databases", "Pinecone", "FAISS",
        "LangChain", "Hugging Face", "Transformers", "BERT", "GPT",
        "OpenAI API", "Gemini API",
        # MLOps / Production
        "MLOps", "Data Engineering", "Spark", "Kafka", "Airflow", "ETL",
        # Architecture / Process
        "REST API", "GraphQL", "Microservices", "System Design",
        "Agile", "Scrum",
    ]

    for skill in skills:
        G.add_node(skill)

    # ── Edges (A enables/leads-to B, with weight 0.0-1.0) ───────────────────
    edges = [
        # Python ecosystem
        ("Python", "Machine Learning", 0.9),
        ("Python", "Data Science", 0.9),
        ("Python", "NLP", 0.85),
        ("Python", "Computer Vision", 0.85),
        ("Python", "FastAPI", 0.9),
        ("Python", "Flask", 0.9),
        ("Python", "Django", 0.9),
        ("Python", "Pandas", 0.95),
        ("Python", "NumPy", 0.95),
        ("Python", "Scikit-learn", 0.9),
        ("Python", "Data Engineering", 0.8),

        # Java ecosystem
        ("Java", "Spring Boot", 0.9),
        ("Java", "Microservices", 0.8),
        ("Java", "Kafka", 0.75),

        # JavaScript ecosystem
        ("JavaScript", "TypeScript", 0.9),
        ("JavaScript", "Node.js", 0.9),
        ("JavaScript", "React", 0.85),
        ("JavaScript", "Express.js", 0.9),
        ("JavaScript", "Next.js", 0.8),
        ("JavaScript", "Vue.js", 0.8),
        ("TypeScript", "React", 0.8),
        ("Node.js", "Express.js", 0.9),
        ("React", "TypeScript", 0.8),
        ("React", "Next.js", 0.85),

        # ML hierarchy
        ("Machine Learning", "Deep Learning", 0.85),
        ("Machine Learning", "MLOps", 0.8),
        ("Machine Learning", "Data Science", 0.9),
        ("Machine Learning", "Scikit-learn", 0.85),

        # Deep Learning hierarchy
        ("Deep Learning", "NLP", 0.85),
        ("Deep Learning", "Computer Vision", 0.85),
        ("Deep Learning", "PyTorch", 0.9),
        ("Deep Learning", "TensorFlow", 0.9),
        ("Deep Learning", "Keras", 0.85),

        # NLP / LLM chain
        ("NLP", "LLM", 0.9),
        ("NLP", "BERT", 0.9),
        ("NLP", "Transformers", 0.9),
        ("NLP", "RAG", 0.8),
        ("NLP", "Hugging Face", 0.85),

        # LLM ecosystem
        ("LLM", "RAG", 0.9),
        ("LLM", "Vector Databases", 0.85),
        ("LLM", "LangChain", 0.9),
        ("LLM", "OpenAI API", 0.9),
        ("LLM", "Gemini API", 0.85),
        ("LLM", "GPT", 0.9),

        # Transformers family
        ("Transformers", "BERT", 0.9),
        ("Transformers", "GPT", 0.85),
        ("Transformers", "Hugging Face", 0.9),
        ("PyTorch", "Transformers", 0.9),
        ("PyTorch", "Deep Learning", 0.9),

        # TensorFlow / Keras
        ("TensorFlow", "Keras", 0.9),
        ("TensorFlow", "Deep Learning", 0.85),

        # RAG / Vector DB
        ("RAG", "Vector Databases", 0.9),
        ("RAG", "LangChain", 0.85),
        ("Vector Databases", "Pinecone", 0.9),
        ("Vector Databases", "FAISS", 0.9),

        # Data Science support
        ("Data Science", "Statistics", 0.9),
        ("Data Science", "Linear Algebra", 0.85),
        ("Data Science", "Probability", 0.85),
        ("Data Science", "Pandas", 0.9),
        ("Data Science", "NumPy", 0.9),
        ("Data Science", "Power BI", 0.75),
        ("Data Science", "Tableau", 0.75),

        # DevOps / Cloud
        ("Docker", "Kubernetes", 0.9),
        ("Docker", "CI/CD", 0.85),
        ("Docker", "MLOps", 0.8),
        ("Kubernetes", "MLOps", 0.8),
        ("AWS", "GCP", 0.7),
        ("AWS", "Docker", 0.75),
        ("GCP", "AWS", 0.7),
        ("Azure", "AWS", 0.7),
        ("CI/CD", "GitHub Actions", 0.9),
        ("Terraform", "AWS", 0.8),
        ("Terraform", "GCP", 0.8),
        ("Terraform", "Azure", 0.8),
        ("Linux", "Docker", 0.8),
        ("Git", "GitHub Actions", 0.85),
        ("Git", "CI/CD", 0.8),

        # MLOps
        ("MLOps", "Docker", 0.85),
        ("MLOps", "Kubernetes", 0.85),
        ("MLOps", "CI/CD", 0.85),
        ("MLOps", "Airflow", 0.75),

        # Data Engineering
        ("Data Engineering", "Spark", 0.9),
        ("Data Engineering", "Kafka", 0.85),
        ("Data Engineering", "Airflow", 0.85),
        ("Data Engineering", "ETL", 0.9),
        ("Data Engineering", "SQL", 0.85),

        # Databases
        ("SQL", "PostgreSQL", 0.9),
        ("SQL", "MySQL", 0.9),
        ("SQL", "Data Engineering", 0.8),
        ("PostgreSQL", "SQL", 0.85),

        # Architecture
        ("Microservices", "REST API", 0.85),
        ("Microservices", "Docker", 0.85),
        ("Microservices", "Kubernetes", 0.8),
        ("System Design", "Microservices", 0.85),
        ("System Design", "REST API", 0.85),
        ("REST API", "GraphQL", 0.75),

        # Process
        ("Agile", "Scrum", 0.9),
        ("Scrum", "Agile", 0.9),
    ]

    for src, dst, weight in edges:
        G.add_edge(src, dst, weight=weight)

    return G


# ---------------------------------------------------------------------------
# Singleton graph instance
# ---------------------------------------------------------------------------

_GRAPH: Optional[nx.DiGraph] = None


def get_graph() -> nx.DiGraph:
    """Return the singleton skill graph (built once, cached)."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_skill_graph()
    return _GRAPH


# ---------------------------------------------------------------------------
# Graph-Expanded Matching
# ---------------------------------------------------------------------------

HOP_CREDIT = 0.6  # credit per graph hop beyond direct match


def graph_match_score(
    candidate_skills: List[str],
    required_skills: List[str],
    max_hops: int = 2,
) -> Tuple[float, Dict[str, str]]:
    """
    Compute a normalized graph-expanded skill match score.

    Returns
    -------
    score : float
        Value in [0, 1]. Direct matches = 1.0 credit,
        1-hop paths = 0.6, 2-hop paths = 0.36, etc.
    match_details : dict
        Maps each required skill → how it was matched
        ('direct', '1-hop via X', '2-hop via X→Y', or 'missing')
    """
    G = get_graph()

    # Normalise skill names for case-insensitive matching
    candidate_set = {s.strip().lower(): s.strip() for s in candidate_skills}
    required_norm = [s.strip() for s in required_skills]

    total_credit = 0.0
    match_details: Dict[str, str] = {}

    for req_skill in required_norm:
        req_lower = req_skill.lower()

        # ── Direct match ────────────────────────────────────────────────────
        if req_lower in candidate_set:
            total_credit += 1.0
            match_details[req_skill] = "direct"
            continue

        # ── Graph-hop matching ───────────────────────────────────────────────
        best_credit = 0.0
        best_path_desc = "missing"

        # Find the node in the graph that matches req_skill (case-insensitive)
        req_node = _find_node(G, req_skill)

        if req_node is not None:
            for cand_skill_lower, cand_skill in candidate_set.items():
                cand_node = _find_node(G, cand_skill)
                if cand_node is None:
                    continue

                # Check if there's a path from candidate skill to required skill
                try:
                    path = nx.shortest_path(G, source=cand_node, target=req_node)
                    hops = len(path) - 1
                    if hops <= max_hops and hops > 0:
                        credit = HOP_CREDIT ** hops
                        if credit > best_credit:
                            best_credit = credit
                            path_str = " → ".join(path[1:])
                            best_path_desc = f"{hops}-hop via {path_str}"
                except nx.NetworkXNoPath:
                    pass
                except nx.NodeNotFound:
                    pass

        total_credit += best_credit
        match_details[req_skill] = best_path_desc

    if not required_norm:
        return 0.0, {}

    score = min(total_credit / len(required_norm), 1.0)
    return score, match_details


def _find_node(G: nx.DiGraph, skill: str) -> Optional[str]:
    """Find a graph node matching the skill name (case-insensitive)."""
    skill_lower = skill.strip().lower()
    for node in G.nodes():
        if node.lower() == skill_lower:
            return node
    return None


def get_skill_neighbors(skill: str, depth: int = 1) -> List[str]:
    """Return all skills reachable from `skill` within `depth` hops."""
    G = get_graph()
    node = _find_node(G, skill)
    if node is None:
        return []

    reachable = set()
    frontier = {node}
    for _ in range(depth):
        next_frontier = set()
        for n in frontier:
            next_frontier.update(G.successors(n))
        reachable.update(next_frontier)
        frontier = next_frontier

    return [n for n in reachable if n != node]


def get_graph_stats() -> Dict:
    """Return graph statistics for display."""
    G = get_graph()
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "skill_list": sorted(G.nodes()),
    }


if __name__ == "__main__":
    stats = get_graph_stats()
    print(f"✅ Skill Graph built: {stats['nodes']} nodes, {stats['edges']} edges")
    score, details = graph_match_score(["PyTorch", "Python"], ["NLP", "MLOps"])
    print(f"\nGraph match (PyTorch+Python vs NLP+MLOps): {score:.2f}")
    for skill, how in details.items():
        print(f"  {skill}: {how}")
