import asyncio
import json
from mcp import Client
from src.server import mcp


async def run_mcp_demo() -> None:
    print("=== MCP Talent Matching Server (In-Memory Protocol Verification) ===")
    async with Client(mcp) as client:
        tools = await client.list_tools()
        templates = await client.list_resource_templates()
        print(f"Registered Tools:     {[t.name for t in tools.tools]}")
        print(f"Resource Templates:   {[r.uri_template for r in templates.resource_templates]}")

        cand_res = await client.read_resource("candidate://CAND-001")
        print(f"\n[Resource candidate://CAND-001]\n{cand_res.contents[0].text}")

        search_res = await client.call_tool(
            "hybrid_search_jobs",
            {"query": "LangGraph agentic RAG workflows and ONNX quantization", "candidate_id": "CAND-001", "top_k": 2},
        )
        print(f"\n[Tool hybrid_search_jobs]\n{search_res.content[0].text}")

        fit_res = await client.call_tool(
            "evaluate_candidate_fit",
            {"candidate_id": "CAND-001", "job_id": "JD-101", "use_llm": True},
        )
        parsed = json.loads(fit_res.content[0].text)
        print(f"\n[Tool evaluate_candidate_fit]\n{json.dumps(parsed, indent=2)}")


if __name__ == "__main__":
    asyncio.run(run_mcp_demo())
