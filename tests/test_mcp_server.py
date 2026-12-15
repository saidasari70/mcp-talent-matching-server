import json
import pytest
from mcp import Client
from src.server import mcp


@pytest.mark.anyio
async def test_mcp_tools_and_resources_e2e() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()
        tool_names = {t.name for t in tools.tools}
        assert {"hybrid_search_jobs", "evaluate_candidate_fit"} <= tool_names

        cand = await client.read_resource("candidate://CAND-001")
        assert "Sai Dasari" in cand.contents[0].text

        search_out = await client.call_tool(
            "hybrid_search_jobs",
            {"query": "LangGraph agentic RAG", "candidate_id": "CAND-001", "top_k": 2},
        )
        hits = json.loads(search_out.content[0].text)
        assert len(hits) == 2
        assert hits[0]["job_id"] == "JD-101"

        fit_out = await client.call_tool(
            "evaluate_candidate_fit",
            {"candidate_id": "CAND-001", "job_id": "JD-101", "use_llm": False},
        )
        report = json.loads(fit_out.content[0].text)
        assert report["match_score"] >= 50
        assert "LangGraph" in report["overlapping_skills"]
