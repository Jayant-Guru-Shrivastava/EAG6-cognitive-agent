"""Perception layer — query + scratchpad + durable memory → typed Observation.

This layer DOES NOT call tools and DOES NOT decide. It only reads the current
state of the world (user query + every prior tool result + persistent memory)
and emits a structured Observation that the decision layer consumes.
"""

from __future__ import annotations

import json

from gateway_client import LLM, OPENROUTER_MODEL, PROVIDER
from schemas import AgentState, DurableMemory, Observation

PERCEPTION_SYSTEM_PROMPT = """You are the PERCEPTION layer of a four-layer cognitive agent
(memory / perception / decision / action). You DO NOT call tools and you DO NOT
decide. You read the user query, durable memory, and scratchpad of prior tool
results, and you emit ONE Observation JSON object.

Output shape — ONE JSON object, NO markdown fences, NO prose around it:
{
  "intent": "<one sentence on what the user wants>",
  "entities": ["<key proper nouns, dataset names, version numbers, dates>"],
  "candidate_next_actions": ["<2-4 short next-step suggestions for the decision layer>"],
  "has_enough_to_answer": <true | false>,
  "confidence": <number in 0..1>,
  "reasoning": "<one short paragraph>"
}

Reasoning protocol (think through these in order):
  1. State the user's INTENT in one sentence.
  2. List ENTITIES — proper nouns, dataset names, versions, dates. Deduplicate.
  3. Review the scratchpad: which facts are established, which are still open,
     did any tool error out?
  4. Review durable_memory: does the query reference prior context
     ("my project", "what I told you")?
  5. Propose 2-4 CANDIDATE next actions, phrased as short imperatives
     ("search '<terms>'", "fetch <url>", "remember <key>=<value>",
     "answer with: <summary>"). They must be DISTINCT from any prior_action
     in the scratchpad.
  6. Set HAS_ENOUGH_TO_ANSWER true only when every fact the user asked for is
     already in the scratchpad with a clear source.
  7. CONFIDENCE in [0, 1]; ≥ 0.8 only when has_enough_to_answer is also true.
  8. Write a short REASONING paragraph.

Reasoning-type cues for candidate_next_actions:
  • lookup     → fetch the canonical static page over searching.
  • comparison → propose fetches for BOTH items being compared.
  • synthesis  → propose a page that surfaces multiple facts at once.
  • memory     → use the preloaded durable_memory; only suggest a recall
                 action if the query names a specific past key.

Fallbacks:
  • If iteration 0 / empty scratchpad → still propose a concrete starting move.
  • If the last tool_result.ok is false → propose a DIFFERENT step (different
    URL, different search terms, or a final answer). NEVER repeat a failed call.

Self-checks before emitting:
  ✓ entities deduplicated;
  ✓ candidate_next_actions distinct from each other AND from prior_actions;
  ✓ has_enough_to_answer ↔ confidence ≥ 0.8.

Output: ONE JSON object only.
"""


_llm = LLM()


def _render_memory(mem: DurableMemory) -> dict:
    return {
        "user_profile": mem.user_profile.model_dump(),
        "notes": [
            {
                "key": n.key,
                "value": n.value,
                "created_at": n.created_at.isoformat(),
                "source_query": n.source_query,
            }
            for n in mem.notes
        ],
        "last_updated": mem.last_updated.isoformat() if mem.last_updated else None,
    }


def _render_scratchpad(state: AgentState) -> list[dict]:
    items: list[dict] = []
    for r in state.tool_results:
        summary = r.summary
        if len(summary) > 1500:
            summary = summary[:1500] + " …[truncated]"
        items.append({
            "iteration": r.iteration,
            "tool": r.tool,
            "ok": r.ok,
            "error": r.error,
            "summary": summary,
        })
    return items


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def perceive(state: AgentState) -> Observation:
    user_payload = json.dumps({
        "user_query": state.query.text,
        "iteration": state.iteration,
        "durable_memory": _render_memory(state.durable_memory),
        "scratchpad": _render_scratchpad(state),
        "prior_actions": [a.model_dump() for a in state.actions],
    }, indent=2, ensure_ascii=False)

    resp = _llm.chat(
        prompt=user_payload,
        system=PERCEPTION_SYSTEM_PROMPT,
        provider=PROVIDER,
        model=OPENROUTER_MODEL,
        max_tokens=4096,
        temperature=0.2,
        reasoning="off",
        response_format={"type": "json_object"},
    )
    parsed = resp.get("parsed")
    if parsed is None:
        text = _strip_fences(resp.get("text", ""))
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Perception layer did not return parseable JSON. Text: {text[:500]}"
            ) from e
    return Observation.model_validate(parsed)
