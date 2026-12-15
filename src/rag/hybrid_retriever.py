import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from src.config import settings
from src.rag.schemas import CandidateProfile, JobPosting, RankedJobHit


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.-]+", text.lower())


class _TfIdfFallbackEmbedder:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0, dtype=np.float32)

    def fit_transform(self, docs: list[str]) -> np.ndarray:
        tokenized = [_tokenize(d) for d in docs]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))
        self.vocab = {t: i for i, t in enumerate(sorted(df.keys()))}
        n = len(docs)
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(df.keys())],
            dtype=np.float32,
        )
        mat = np.zeros((n, len(self.vocab)), dtype=np.float32)
        for r, toks in enumerate(tokenized):
            for t, c in Counter(toks).items():
                col = self.vocab[t]
                mat[r, col] = (1.0 + math.log(c)) * self.idf[col]
        return mat

    def transform(self, queries: list[str]) -> np.ndarray:
        mat = np.zeros((len(queries), len(self.vocab)), dtype=np.float32)
        for r, q in enumerate(queries):
            for t, c in Counter(_tokenize(q)).items():
                col = self.vocab.get(t)
                if col is not None:
                    mat[r, col] = (1.0 + math.log(c)) * self.idf[col]
        return mat


class HybridTalentRetriever:
    def __init__(self, corpus_path: str | Path = "data/talent_corpus.json") -> None:
        raw = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        self.jobs: list[JobPosting] = [JobPosting(**j) for j in raw["jobs"]]
        self.candidates: dict[str, CandidateProfile] = {
            c["candidate_id"]: CandidateProfile(**c) for c in raw["candidates"]
        }
        self.jobs_by_id: dict[str, JobPosting] = {j.job_id: j for j in self.jobs}

        docs = [self._job_doc(j) for j in self.jobs]
        self.bm25 = BM25Okapi([_tokenize(d) for d in docs])

        self._fastembed = None
        self._tfidf = None
        try:
            from fastembed import TextEmbedding

            probe = TextEmbedding(model_name=settings.embedding_model)
            _ = next(iter(probe.embed(["probe"])))
            self._fastembed = probe
            vecs = np.asarray(list(probe.embed(docs)), dtype=np.float32)
        except Exception:
            self._tfidf = _TfIdfFallbackEmbedder()
            vecs = self._tfidf.fit_transform(docs)

        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        self.doc_matrix = vecs / np.where(norms == 0, 1.0, norms)

    @staticmethod
    def _job_doc(job: JobPosting) -> str:
        skills = ", ".join(job.required_skills + job.nice_to_have)
        return f"{job.title} at {job.company} ({job.location}). Skills: {skills}. {job.description}"

    def search_jobs(self, query: str, candidate_skills: list[str] | None = None, top_k: int = 3) -> list[RankedJobHit]:
        q_tokens = _tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_order = np.argsort(bm25_scores)[::-1]
        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}

        if self._fastembed is not None:
            q_vec = np.asarray(next(iter(self._fastembed.embed([query]))), dtype=np.float32)
        else:
            assert self._tfidf is not None
            q_vec = self._tfidf.transform([query])[0]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        dense_scores = self.doc_matrix @ q_vec
        dense_order = np.argsort(dense_scores)[::-1]
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        k = settings.rrf_k
        fused: list[tuple[int, float]] = []
        for idx in range(len(self.jobs)):
            rrf = (1.0 / (k + bm25_ranks[idx])) + (1.0 / (k + dense_ranks[idx]))
            fused.append((idx, rrf))
        fused.sort(key=lambda item: item[1], reverse=True)

        norm_cand_skills = {s.lower() for s in (candidate_skills or [])}
        results: list[RankedJobHit] = []
        for idx, rrf_score in fused[:top_k]:
            job = self.jobs[idx]
            overlap = [s for s in job.required_skills if s.lower() in norm_cand_skills]
            results.append(
                RankedJobHit(
                    job_id=job.job_id,
                    title=job.title,
                    company=job.company,
                    location=job.location,
                    rrf_score=round(rrf_score, 6),
                    bm25_rank=bm25_ranks[idx],
                    dense_rank=dense_ranks[idx],
                    matched_skills=overlap,
                )
            )
        return results
