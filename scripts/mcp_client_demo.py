"""
Client de demonstration MCP : lance mcp_server.py en stdio et teste les 3 outils
avec differents roles (Employee vs HR Manager vs Finance Manager).

Usage (depuis la racine du projet ou scripts/) :
    python scripts/mcp_client_demo.py
"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"


def _parse_result(result) -> dict:
    text_parts = [c.text for c in result.content if hasattr(c, "text")]
    raw = "\n".join(text_parts)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw": raw}


async def run_demo() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Outils MCP disponibles :", [t.name for t in tools.tools])

            print("\n=== 1. Permissions utilisateur (u_emp_01 vs u_hr_01) ===")
            for uid in ("u_emp_01", "u_hr_01"):
                res = _parse_result(await session.call_tool("get_user_permissions", {"user_id": uid}))
                user = res.get("user", {})
                docs = [d["doc_id"] for d in res.get("accessible_documents", [])]
                print(f"{uid} ({user.get('role')}): {len(docs)} documents -> {docs}")

            print("\n=== 2. Metadonnees document HR-08 (confidentiel) ===")
            for uid in ("u_emp_01", "u_hr_01"):
                res = _parse_result(
                    await session.call_tool("get_document_metadata", {"user_id": uid, "doc_id": "HR-08"})
                )
                print(f"{uid} -> authorized={res.get('authorized')} | {res.get('title') or res.get('error')}")

            print("\n=== 3. Recherche filtree sur 'How are PIP goals defined?' ===")
            for uid in ("u_emp_01", "u_hr_01"):
                res = _parse_result(
                    await session.call_tool(
                        "search_documents",
                        {"user_id": uid, "query": "How are PIP goals defined?", "top_k": 3},
                    )
                )
                hits = [(p["passage_id"], p["confidentiality"], p["rerank_score"]) for p in res.get("passages", [])]
                print(f"{uid} ({res.get('user', {}).get('role')}) -> {hits}")


if __name__ == "__main__":
    asyncio.run(run_demo())
