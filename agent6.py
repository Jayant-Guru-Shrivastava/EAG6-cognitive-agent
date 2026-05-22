"""Four-layer cognitive agent — entry point.

Wires memory.load_memory() → perception → decision → action in a loop with:
  • Action-fingerprint anti-loop guard (force-emit FinalAnswer on repeat).
  • Gateway 5xx single-retry wrapper around perception + decision calls.
  • Per-iteration pretty-print to stderr; FinalAnswer printed to stdout.

Usage:
    uv run python agent6.py "your query here" [--max-iters N]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time

import httpx

from mcp import ClientSession
from mcp.client.stdio import stdio_client

import memory
from action import ActionDispatcher, server_params
from decision import decide
from perception import perceive
from schemas import (
    AgentState,
    AnyAction,
    FetchAction,
    FinalAnswer,
    Query,
    RecallAction,
    RememberAction,
    SearchAction,
    ToolResult,
)

DEFAULT_MAX_ITERS = 8
RETRY_SLEEP_S = 2.0


# ---------------------------------------------------------------- gateway retry


def _with_gateway_retry(fn, *args, **kwargs):
    """Single retry on transient gateway issues: 5xx HTTP status, or a
    RuntimeError raised when the LLM truncates its JSON output. Anything
    else propagates."""
    try:
        return fn(*args, **kwargs)
    except httpx.HTTPStatusError as e:
        status = e.response.status_code if e.response is not None else 0
        if 500 <= status < 600:
            print(f"[retry] gateway returned {status}; sleeping {RETRY_SLEEP_S}s before retry", file=sys.stderr)
            time.sleep(RETRY_SLEEP_S)
            return fn(*args, **kwargs)
        raise
    except RuntimeError as e:
        if "did not return parseable JSON" in str(e):
            print(f"[retry] LLM returned truncated JSON; sleeping {RETRY_SLEEP_S}s before retry", file=sys.stderr)
            time.sleep(RETRY_SLEEP_S)
            return fn(*args, **kwargs)
        raise


# ---------------------------------------------------------------- anti-loop


def _fingerprint(action: AnyAction) -> str:
    if isinstance(action, SearchAction):
        payload = ("search", action.query.lower().strip(), action.max_results)
    elif isinstance(action, FetchAction):
        payload = ("fetch", action.url.lower().strip())
    elif isinstance(action, RememberAction):
        payload = ("remember", action.key, json.dumps(action.value, sort_keys=True, default=str))
    elif isinstance(action, RecallAction):
        payload = ("recall", action.key or "<all>")
    elif isinstance(action, FinalAnswer):
        payload = ("final", action.answer[:64])
    else:
        payload = (type(action).__name__,)
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:16]


def _force_final_answer(state: AgentState, reason: str) -> FinalAnswer:
    good = [r for r in state.tool_results if r.ok and r.tool != "final"]
    fragments = [f"[{r.tool} iter {r.iteration}] {r.summary}" for r in good[-4:]]
    body = "\n\n---\n\n".join(fragments) if fragments else "(no successful tool results collected)"
    sources = []
    for r in good:
        if isinstance(r.raw, dict):
            url = r.raw.get("url") or (r.raw.get("text", "") and "")
            if url:
                sources.append(url)
        elif isinstance(r.raw, list):
            for h in r.raw[:3]:
                if isinstance(h, dict) and h.get("url"):
                    sources.append(h["url"])
    return FinalAnswer(
        answer=f"[LOOP-GUARD triggered: {reason}]\n\nPartial evidence gathered:\n\n{body}",
        sources=list(dict.fromkeys(sources))[:5],
    )


# ---------------------------------------------------------------- pretty-print


def _print_header(state: AgentState) -> None:
    print(f"[agent6] Query: {state.query.text}", file=sys.stderr)
    profile = state.durable_memory.user_profile.model_dump(exclude_defaults=True)
    notes = len(state.durable_memory.notes)
    print(f"[agent6] Memory at startup: profile={profile or '(empty)'}, notes={notes}", file=sys.stderr)
    print("", file=sys.stderr)


def _print_iter(iteration: int, obs, action, result: ToolResult) -> None:
    print(f"--- Iteration {iteration} ---", file=sys.stderr)
    print(f"[perceive] intent='{obs.intent}' confidence={obs.confidence:.2f} enough={obs.has_enough_to_answer}", file=sys.stderr)
    if obs.candidate_next_actions:
        for c in obs.candidate_next_actions[:4]:
            print(f"           • {c}", file=sys.stderr)
    kind = type(action).__name__
    print(f"[decide]   {kind}: {action.model_dump_json()[:300]}", file=sys.stderr)
    summary_first_line = (result.summary or "").splitlines()[0][:300]
    status = "OK" if result.ok else f"ERR({result.error})"
    print(f"[action]   {result.tool} [{status}]: {summary_first_line}", file=sys.stderr)
    print("", file=sys.stderr)


def _print_final(answer: FinalAnswer) -> None:
    print("================ FINAL ANSWER ================")
    print(answer.answer)
    if answer.sources:
        print("\nSources:")
        for s in answer.sources:
            print(f"  - {s}")
    print("==============================================")


# ---------------------------------------------------------------- main loop


async def run_agent(query_text: str, max_iters: int = DEFAULT_MAX_ITERS) -> int:
    durable = memory.load_memory()
    state = AgentState(
        query=Query(text=query_text),
        durable_memory=durable,
    )
    _print_header(state)
    seen_fingerprints: set[str] = set()

    async with stdio_client(server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            dispatcher = ActionDispatcher(session)

            for i in range(1, max_iters + 1):
                state.iteration = i

                obs = _with_gateway_retry(perceive, state)
                state.observations.append(obs)

                action = _with_gateway_retry(decide, state, obs)

                fp = _fingerprint(action)
                if not isinstance(action, FinalAnswer) and fp in seen_fingerprints:
                    action = _force_final_answer(state, f"action repeated at iter {i}: {type(action).__name__}")
                    fp = _fingerprint(action)
                seen_fingerprints.add(fp)

                result = await dispatcher.dispatch(action, iteration=i)
                state.actions.append(action)
                state.tool_results.append(result)
                _print_iter(i, obs, action, result)

                if isinstance(action, FinalAnswer):
                    _print_final(action)
                    return 0

            # cap exceeded — force a FinalAnswer from scratchpad
            forced = _force_final_answer(state, f"iteration cap of {max_iters} reached")
            state.actions.append(forced)
            state.tool_results.append(ActionDispatcher._final(forced, iteration=max_iters + 1))
            _print_final(forced)
            return 2


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EAG6 four-layer cognitive agent")
    p.add_argument("query", help="The user query for this run.")
    p.add_argument("--max-iters", type=int, default=DEFAULT_MAX_ITERS)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(asyncio.run(run_agent(args.query, max_iters=args.max_iters)))
