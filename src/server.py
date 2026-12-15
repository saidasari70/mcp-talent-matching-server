import json
from mcp.server import MCPServer
from src.rag.analyzer import analyze_candidate_job_fit
from src.rag.hybrid_retriever import HybridTalentRetriever

mcp = MCPServer("talent-matching-mcp")
retriever = HybridTalentRetriever()


@mcp.resource("candidate://{candidate_id}")
def get_candidate_profile(candidate_id: str) -> str:
    """Read a candidate profile JSON document by candidate_id (e.g., CAND-001)."""
    cand = retriever.candidates.get(candidate_id)
    if not cand:
        raise ValueError(f"Candidate '{candidate_id}' not found.")
    return cand.model_dump_json(indent=2)


@mcp.resource("job://{job_id}")
def get_job_posting(job_id: str) -> str:
    """Read a job description JSON document by job_id (e.g., JD-101)."""
    job = retriever.jobs_by_id.get(job_id)
    if not job:
        raise ValueError(f"Job '{job_id}' not found.")
    return job.model_dump_json(indent=2)


@mcp.tool()
def hybrid_search_jobs(query: str, candidate_id: str = "", top_k: int = 3) -> str:
    """Search job postings using Hybrid BM25 + Dense Vector Reciprocal Rank Fusion (RRF)."""
    cand = retriever.candidates.get(candidate_id) if candidate_id else None
    hits = retriever.search_jobs(
        query=query,
        candidate_skills=cand.skills if cand else None,
        top_k=top_k,
    )
    return json.dumps([h.model_dump() for h in hits], indent=2)


@mcp.tool()
def evaluate_candidate_fit(candidate_id: str, job_id: str, use_llm: bool = True) -> str:
    """Run structured skill-gap and interview readiness analysis for a candidate and job pair."""
    cand = retriever.candidates.get(candidate_id)
    job = retriever.jobs_by_id.get(job_id)
    if not cand:
        raise ValueError(f"Candidate '{candidate_id}' not found.")
    if not job:
        raise ValueError(f"Job '{job_id}' not found.")
    report = analyze_candidate_job_fit(cand, job, use_llm=use_llm)
    return report.model_dump_json(indent=2)


@mcp.prompt()
def interview_prep_prompt(candidate_id: str, job_id: str) -> str:
    """Generate a tailored technical interview preparation prompt for a candidate and target JD."""
    cand = retriever.candidates.get(candidate_id)
    job = retriever.jobs_by_id.get(job_id)
    if not cand or not job:
        return f"Prepare technical interview questions for candidate {candidate_id} and job {job_id}."
    return (
        f"You are a Principal AI Hiring Manager interviewing {cand.name} ({cand.summary}) "
        f"for the role '{job.title}' at {job.company}. Required skills: {', '.join(job.required_skills)}. "
        "Ask 5 targeted architectural questions focusing on system trade-offs and any missing skills."
    )


if __name__ == "__main__":
    mcp.run()
