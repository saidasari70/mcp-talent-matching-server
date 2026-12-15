from google import genai
from google.genai import types
from src.config import settings
from src.rag.schemas import CandidateProfile, GapAnalysisReport, JobPosting


def analyze_candidate_job_fit(
    candidate: CandidateProfile,
    job: JobPosting,
    use_llm: bool = True,
) -> GapAnalysisReport:
    cand_lower = {s.lower() for s in candidate.skills}
    overlapping = [s for s in job.required_skills if s.lower() in cand_lower]
    missing = [s for s in job.required_skills if s.lower() not in cand_lower]
    base_score = int(round((len(overlapping) / max(1, len(job.required_skills))) * 100))

    if use_llm and settings.google_api_key:
        try:
            client = genai.Client(api_key=settings.google_api_key)
            prompt = (
                "Evaluate candidate-to-job fit and return a structured GapAnalysisReport.\n\n"
                f"Candidate: {candidate.model_dump_json()}\n"
                f"Job: {job.model_dump_json()}\n"
                f"Computed Skill Overlap: {overlapping}\n"
                f"Missing Required Skills: {missing}\n"
            )
            resp = client.models.generate_content(
                model=settings.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=GapAnalysisReport,
                    temperature=0.1,
                ),
            )
            if resp.text:
                report = GapAnalysisReport.model_validate_json(resp.text)
                report.generated_by = settings.model_name
                return report
        except Exception:
            pass

    return GapAnalysisReport(
        candidate_id=candidate.candidate_id,
        job_id=job.job_id,
        match_score=base_score,
        overlapping_skills=overlapping,
        missing_required_skills=missing,
        interview_focus_areas=[f"Deep-dive on {s}" for s in (missing[:2] or overlapping[:2])],
        summary_recommendation=(
            f"{candidate.name} matches {len(overlapping)}/{len(job.required_skills)} required skills "
            f"for {job.title} ({base_score}% deterministic skill coverage)."
        ),
        generated_by="deterministic_skill_matcher",
    )
