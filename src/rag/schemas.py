from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    job_id: str
    title: str
    company: str
    location: str
    required_skills: list[str]
    nice_to_have: list[str] = Field(default_factory=list)
    description: str


class CandidateProfile(BaseModel):
    candidate_id: str
    name: str
    target_role: str
    experience_years: float
    skills: list[str]
    summary: str


class RankedJobHit(BaseModel):
    job_id: str
    title: str
    company: str
    location: str
    rrf_score: float
    bm25_rank: int
    dense_rank: int
    matched_skills: list[str]


class GapAnalysisReport(BaseModel):
    candidate_id: str
    job_id: str
    match_score: int = Field(ge=0, le=100)
    overlapping_skills: list[str]
    missing_required_skills: list[str]
    interview_focus_areas: list[str]
    summary_recommendation: str
    generated_by: str
