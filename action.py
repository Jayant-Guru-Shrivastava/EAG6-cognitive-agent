"""Action layer — dispatches a typed Action to the MCP server over stdio.

Every dispatch returns a typed ToolResult. The MCP `ClientSession` (and the
underlying `stdio_client` subprocess) are owned by the agent loop because the
MCP SDK uses anyio task groups whose `__aenter__` / `__aexit__` must run in
the same task. The agent enters those context managers around the loop with
`async with stdio_client(...) ... async with ClientSession(...)` and passes
the live session into this dispatcher.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters

from schemas import (
    AnyAction,
    FetchAction,
    FinalAnswer,
    RecallAction,
    RememberAction,
    SearchAction,
    ToolResult,
)

MCP_SERVER_PATH = Path(__file__).parent / "mcp_server.py"


def server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
        cwd=str(MCP_SERVER_PATH.parent),
    )


def _tool_payload(result: Any) -> Any:
    """Extract the tool's Python return value from an MCP CallToolResult.

    FastMCP returns the full typed value under `structuredContent.result`
    (one round-trip through JSON). The legacy `content` field carries the
    same data split into one TextContent per list element — useful as a
    fallback when `structuredContent` is absent.
    """
    sc = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if isinstance(sc, dict) and "result" in sc:
        return sc["result"]
    content = getattr(result, "content", None) or []
    if not content:
        return {}
    items: list[Any] = []
    for c in content:
        text = getattr(c, "text", None)
        if text is None:
            continue
        try:
            items.append(json.loads(text))
        except json.JSONDecodeError:
            items.append(text)
    if len(items) == 1:
        return items[0]
    return items


class ActionDispatcher:
    """Thin dispatcher that pattern-matches an Action and calls the right MCP tool."""

    def __init__(self, session: ClientSession) -> None:
        self.session = session

    async def dispatch(self, action: AnyAction, iteration: int) -> ToolResult:
        if isinstance(action, SearchAction):
            return await self._search(action, iteration)
        if isinstance(action, FetchAction):
            return await self._fetch(action, iteration)
        if isinstance(action, RememberAction):
            return await self._remember(action, iteration)
        if isinstance(action, RecallAction):
            return await self._recall(action, iteration)
        if isinstance(action, FinalAnswer):
            return self._final(action, iteration)
        raise ValueError(f"Unknown action kind: {action!r}")

    # ------------------------------------------------------------------ search

    async def _search(self, action: SearchAction, iteration: int) -> ToolResult:
        try:
            res = await self.session.call_tool(
                "web_search",
                {"query": action.query, "max_results": action.max_results},
            )
        except Exception as e:
            return ToolResult(
                iteration=iteration, tool="web_search", ok=False,
                summary=f"search call raised: {e}", error=str(e),
            )
        if getattr(res, "isError", False):
            return ToolResult(
                iteration=iteration, tool="web_search", ok=False,
                summary=f"search returned an error for '{action.query}'",
                error=str(_tool_payload(res))[:300],
            )
        hits = _tool_payload(res)
        if not isinstance(hits, list) or not hits:
            return ToolResult(
                iteration=iteration, tool="web_search", ok=True,
                summary=f"web_search('{action.query}') returned no hits.",
                raw=[] if not hits else hits,
            )
        lines = [f"web_search('{action.query}') → {len(hits)} hits:"]
        for h in hits[:action.max_results]:
            title = (h.get("title") or "").strip()[:120]
            url = (h.get("url") or "").strip()
            snip = (h.get("snippet") or "").strip().replace("\n", " ")[:240]
            lines.append(f"  • {title}\n    {url}\n    {snip}")
        return ToolResult(
            iteration=iteration, tool="web_search", ok=True,
            summary="\n".join(lines), raw=hits,
        )

    # ------------------------------------------------------------------ fetch

    async def _fetch(self, action: FetchAction, iteration: int) -> ToolResult:
        try:
            res = await self.session.call_tool("fetch_url", {"url": action.url})
        except Exception as e:
            return ToolResult(
                iteration=iteration, tool="fetch_url", ok=False,
                summary=f"fetch call raised: {e}", error=str(e),
            )
        if getattr(res, "isError", False):
            return ToolResult(
                iteration=iteration, tool="fetch_url", ok=False,
                summary=f"fetch_url({action.url}) returned an error",
                error=str(_tool_payload(res))[:300],
            )
        data = _tool_payload(res)
        if not isinstance(data, dict):
            return ToolResult(
                iteration=iteration, tool="fetch_url", ok=False,
                summary=f"fetch_url({action.url}) returned unexpected payload",
                error=str(data)[:300],
            )
        text = str(data.get("text") or "")
        sliced = text[:4000]
        more = " …[truncated]" if len(text) > 4000 else ""
        summary = (
            f"fetch_url({action.url}) [status={data.get('status')}, "
            f"bytes={data.get('length_bytes')}]:\n{sliced}{more}"
        )
        return ToolResult(
            iteration=iteration, tool="fetch_url", ok=True,
            summary=summary, raw=data,
        )

    # ------------------------------------------------------------------ memory

    async def _remember(self, action: RememberAction, iteration: int) -> ToolResult:
        try:
            res = await self.session.call_tool(
                "memory_remember",
                {
                    "key": action.key,
                    "value": action.value,
                    "source_query": action.source_query,
                },
            )
        except Exception as e:
            return ToolResult(
                iteration=iteration, tool="memory_remember", ok=False,
                summary=f"memory_remember raised: {e}", error=str(e),
            )
        if getattr(res, "isError", False):
            return ToolResult(
                iteration=iteration, tool="memory_remember", ok=False,
                summary=f"memory_remember('{action.key}') returned an error",
                error=str(_tool_payload(res))[:300],
            )
        data = _tool_payload(res)
        mem = data.get("memory", {}) if isinstance(data, dict) else {}
        profile = mem.get("user_profile", {})
        notes_count = len(mem.get("notes", []))
        summary = (
            f"memory_remember('{action.key}') persisted. "
            f"user_profile={profile}, notes={notes_count}."
        )
        return ToolResult(
            iteration=iteration, tool="memory_remember", ok=True,
            summary=summary, raw=data,
        )

    async def _recall(self, action: RecallAction, iteration: int) -> ToolResult:
        try:
            res = await self.session.call_tool(
                "memory_recall",
                {"key": action.key} if action.key else {},
            )
        except Exception as e:
            return ToolResult(
                iteration=iteration, tool="memory_recall", ok=False,
                summary=f"memory_recall raised: {e}", error=str(e),
            )
        if getattr(res, "isError", False):
            return ToolResult(
                iteration=iteration, tool="memory_recall", ok=False,
                summary=f"memory_recall returned an error",
                error=str(_tool_payload(res))[:300],
            )
        data = _tool_payload(res)
        if action.key is None:
            mem = data.get("memory", {}) if isinstance(data, dict) else {}
            summary = (
                f"memory_recall() → user_profile={mem.get('user_profile', {})}, "
                f"notes={len(mem.get('notes', []))}."
            )
        else:
            if isinstance(data, dict) and data.get("found"):
                summary = f"memory_recall('{action.key}') = {data.get('value')!r}"
            else:
                summary = f"memory_recall('{action.key}') → NOT FOUND"
        return ToolResult(
            iteration=iteration, tool="memory_recall", ok=True,
            summary=summary, raw=data,
        )

    # ------------------------------------------------------------------ final

    @staticmethod
    def _final(action: FinalAnswer, iteration: int) -> ToolResult:
        summary = action.answer
        if action.sources:
            summary += "\nSources:\n" + "\n".join(f"  - {s}" for s in action.sources)
        return ToolResult(
            iteration=iteration, tool="final", ok=True,
            summary=summary,
            raw={"answer": action.answer, "sources": action.sources},
        )
