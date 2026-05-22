"""Decision layer — query + observation + scratchpad → typed Action.

The LLM emits a flat `DecisionResponse` (single `kind` discriminator + flat
optional fields). The decision layer converts that into one of the typed
Action classes via `_to_action`, then wraps it in `DecisionEnvelope` so the
agent loop has both the rationale and the typed Action.
"""

from __future__ import annotations

import json

from gateway_client import LLM, OPENROUTER_MODEL, PROVIDER
from schemas import (
    AgentState,
    AnyAction,
    DecisionEnvelope,
    DecisionResponse,
    DurableMemory,
    FetchAction,
    FinalAnswer,
    Observation,
    RecallAction,
    RememberAction,
    SearchAction,
)

DECISION_SYSTEM_PROMPT = """You are the DECISION layer of a four-layer cognitive agent
(memory / perception / decision / action). You read the user query, the perception
Observation, prior actions, durable memory, and scratchpad, then pick EXACTLY ONE
next action. The action layer will dispatch it via MCP and return a ToolResult.

You DO NOT execute tools yourself. You emit one JSON object and stop.

Output shape — ONE JSON object, NO markdown fences, NO prose:
{
  "rationale": "<one short sentence on why this action>",
  "kind": "<one of: search | fetch | remember | recall | final>",

  // include only the fields for the chosen kind
  "query": "<for search>",
  "max_results": <int, default 5, for search>,
  "url": "<https://… for fetch>",
  "key": "<for remember | recall>",
  "value": "<for remember; a string OR an object>",
  "source_query": "<for remember>",
  "answer": "<for final>",
  "sources": ["<for final; list of URLs that back the answer>"]
}

Action semantics:
  • search   — web search (Tavily primary, DuckDuckGo fallback). Use only when
               you don't know a canonical URL.
  • fetch    — clean-markdown fetch via crawl4ai. Use when you have a URL
               (prefer static HTML).
  • remember — persist a fact. Use ONLY when the user explicitly asks to
               remember something. If `value` is an object with the keys
               project_type / domain / subdomain / constraints /
               preferred_modalities, those are merged into the typed
               user_profile automatically.
  • recall   — read memory by key. RARELY needed: memory is already preloaded
               into your prompt. Use only if the user names a specific past key.
  • final    — end the loop. `answer` is what the user sees.

Four rules (any violation = wrong action):

  1. PRECISION — for dates, versions, counts, sizes, leaderboard names: fetch
     the canonical static page. Examples:
       CIFAR-10 / CIFAR-100 → https://www.cs.toronto.edu/~kriz/cifar.html
       MNIST                → https://yann.lecun.com/exdb/mnist/
       SQuAD                → https://rajpurkar.github.io/SQuAD-explorer/
       ImageNet / ILSVRC    → https://www.image-net.org/challenges/LSVRC/2012/
       HuggingFace dataset  → https://huggingface.co/api/datasets/<id>
     Never trust a search snippet for a number.

  2. ANTI-LOOP — never emit the SAME url or the SAME search query twice in one
     run. Inspect prior_actions and scratchpad before choosing. If a URL
     returned an error or low-confidence content, treat it as exhausted.

  3. MEMORY — durable_memory is already in your context. Do NOT emit a recall
     action unless the user query names a specific past key not visible. When
     responding to "based on what you remember about me" or implicit
     references like "for my project", use the preloaded user_profile directly.

  4. FALLBACK — if observation.has_enough_to_answer is true, emit a final
     action immediately. If iteration ≥ 6 and you still lack one fact, emit a
     final action with the best partial evidence — cap-burning is worse than
     an imperfect answer.

Reasoning protocol:
  1. What does the user ultimately need? (one sentence)
  2. What is ALREADY in the scratchpad? Which facts are still missing?
  3. Which action kind fits the missing piece?
  4. Apply the four rules — does my choice violate any?
  5. Write rationale + emit JSON.

Self-check before emitting:
  ✓ exactly one kind chosen;
  ✓ all four rules respected (PRECISION, ANTI-LOOP, MEMORY, FALLBACK);
  ✓ for fetch: url starts with http/https;
  ✓ for search: query is concrete (not "more info on X");
  ✓ for final: every fact in `answer` traces to a scratchpad tool_result —
     no invented numbers, no invented citations.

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
            }
            for n in mem.notes
        ],
    }


def _render_scratchpad(state: AgentState) -> list[dict]:
    items: list[dict] = []
    for r in state.tool_results:
        summary = r.summary
        if len(summary) > 2500:
            summary = summary[:2500] + " …[truncated]"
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


def _to_action(resp: DecisionResponse) -> AnyAction:
    if resp.kind == "search":
        if not resp.query:
            raise ValueError("search action requires `query`")
        return SearchAction(query=resp.query, max_results=resp.max_results)
    if resp.kind == "fetch":
        if not resp.url:
            raise ValueError("fetch action requires `url`")
        return FetchAction(url=resp.url)
    if resp.kind == "remember":
        if not resp.key or resp.value is None:
            raise ValueError("remember action requires `key` and `value`")
        return RememberAction(
            key=resp.key,
            value=resp.value,
            source_query=resp.source_query,
        )
    if resp.kind == "recall":
        return RecallAction(key=resp.key)
    if resp.kind == "final":
        if not resp.answer:
            raise ValueError("final action requires `answer`")
        return FinalAnswer(answer=resp.answer, sources=resp.sources)
    raise ValueError(f"unknown decision kind: {resp.kind!r}")


def decide(state: AgentState, observation: Observation) -> AnyAction:
    user_payload = json.dumps({
        "user_query": state.query.text,
        "iteration": state.iteration,
        "observation": observation.model_dump(),
        "durable_memory": _render_memory(state.durable_memory),
        "scratchpad": _render_scratchpad(state),
        "prior_actions": [a.model_dump() for a in state.actions],
    }, indent=2, ensure_ascii=False)

    resp = _llm.chat(
        prompt=user_payload,
        system=DECISION_SYSTEM_PROMPT,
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
                f"Decision layer did not return parseable JSON. Text: {text[:500]}"
            ) from e
    decision = DecisionResponse.model_validate(parsed)
    action = _to_action(decision)
    # Validate the envelope contract too (rationale + typed Action)
    DecisionEnvelope(rationale=decision.rationale, action=action)
    return action
