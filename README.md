# EAG6 Session 6 — Four-Layer Cognitive Agent

A small cognitive agent for **Public Dataset Discovery** built from four
typed, separately-evaluated layers — **memory / perception / decision / action** —
wired in a loop by [`agent6.py`](agent6.py).

* Every LLM call goes through the supplied [`llm_gatewayV3/`](llm_gatewayV3/)
  (FastAPI on `:8101`), with `provider="openrouter"` + `model="google/gemini-2.5-flash"`.
* Every tool call goes over MCP stdio to the supplied
  [`mcp_server.py`](mcp_server.py) — extended in-place with three new
  **memory tools** (`memory_remember`, `memory_recall`, `memory_forget`).
* Every cross-layer boundary uses a Pydantic v2 contract from
  [`schemas.py`](schemas.py). No free-form dicts between layers. No regex
  on LLM output.
* `state/` is git-ignored and cleanable between attempts — durable memory
  for the assignment lives at `state/memory.json`.

---

## Architecture

```
         ┌────────────┐  Query             ┌────────────┐  Action     ┌──────────────┐
         │  MEMORY    │  + AgentState  ──▶ │  DECISION  │  ─────────▶ │  ACTION      │
         │ (state/    │     (typed)        │   (LLM)    │             │  (MCP stdio) │
         │  *.json)   │                    └────────────┘             └──────┬───────┘
         └──────▲─────┘                                                      │
                │  Observation                                               │ ToolResult
                │  appended to                                               │  (typed)
                │  scratchpad                                                ▼
                │                          ┌────────────┐
                └──────────────────────────│ PERCEPTION │
                                           │   (LLM)    │
                                           └────────────┘
```

Every arrow is one of the Pydantic v2 classes in `schemas.py`:
`Query`, `Observation`, `Action` (discriminated union over
`SearchAction | FetchAction | RememberAction | RecallAction | FinalAnswer`),
`DecisionEnvelope`, `DecisionResponse`, `ToolResult`, `DurableMemory`,
`AgentState`.

### MCP-hosted memory — single-writer rule

`memory.py` owns the JSON file and the schema. The MCP subprocess is the
**sole writer**: every `RememberAction` / `forget` flows through MCP, which
calls into the same `memory.py` and commits via POSIX-atomic
`tmp + os.replace`. The agent process only READS via `memory.load_memory()`
at startup (cold path; cheaper than a round-trip through MCP).

### Reliability bundle (in `agent6.py` + `decision.py`)

1. **Action-fingerprint anti-loop guard** — if the LLM tries to emit the same
   `(kind, canonical_params)` twice, the loop force-emits a `FinalAnswer`
   built from whatever the scratchpad has.
2. **Gateway 5xx / truncated-JSON single retry** — `_with_gateway_retry`
   retries one time on transient HTTP 5xx or truncated JSON output.
3. **PRECISION rule** in the decision prompt — for dates/versions/counts,
   prefer the canonical static page (`cs.toronto.edu/~kriz/cifar.html`,
   `yann.lecun.com/exdb/mnist/`, `rajpurkar.github.io/SQuAD-explorer/`,
   `image-net.org/...`) over a search snippet.
4. **ANTI-LOOP rule** in the decision prompt — never emit the same URL or
   search query twice in one run.

---

## File layout

```
.
├── pyproject.toml          (uv-managed)
├── .env                    (OPEN_ROUTER_API_KEY + OPENROUTER_MODEL + TAVILY_API_KEY)
├── .env.example
├── .gitignore              (.env, state/, sandbox/, gateway_v3.db, usage.json, __pycache__/, .venv/)
├── README.md               (this file)
├── schemas.py              (all Pydantic v2 contracts)
├── memory.py               (schema-owner + atomic IO)
├── perception.py           (gateway → Observation)  + PERCEPTION_SYSTEM_PROMPT
├── decision.py             (gateway → Action)        + DECISION_SYSTEM_PROMPT
├── action.py               (MCP stdio dispatcher)
├── agent6.py               (the loop: load memory → perceive → decide → act → repeat)
├── gateway_client.py       (one-line bootstrap that exposes llm_gatewayV3.client.LLM)
├── pop_validator.py        (PoP rubric runner)
├── this.md                 (the PoP rubric — supplied prompt evaluator)
├── mcp_server.py           (supplied; ADD memory_remember/recall/forget tools)
├── llm_gatewayV3/          (supplied; unchanged)
├── state/                  (gitignored; memory.json lives here)
├── sandbox/                (MCP file-tool sandbox; gitignored)
├── pop/                    (PoP JSON outputs)
└── transcripts/            (captured terminal output of every query + the PoP run)
```

---

## How to run

### One-time setup

```bash
cd /Users/anshika/Session6
cp .env.example .env             # then fill in OPEN_ROUTER_API_KEY (+ optionally TAVILY_API_KEY)
uv sync                          # install python deps into .venv
uv run playwright install chromium    # crawl4ai needs this once (~92 MB)
```

### Start the LLM gateway (Terminal 1)

```bash
cd /Users/anshika/Session6/llm_gatewayV3
bash run.sh                      # starts FastAPI on :8101
```

### Run a query (Terminal 2)

```bash
cd /Users/anshika/Session6
uv run python agent6.py "<your query here>"
```

### Reproduce the full four-query demo

```bash
cd /Users/anshika/Session6
rm -rf state/ sandbox/ usage.json    # clean slate

uv run python agent6.py "What is the number of training images in the CIFAR-10 dataset, and how many classes does it contain?"
uv run python agent6.py "Compare MNIST and CIFAR-10: how many training images does each have, and what are the image dimensions in pixels?"

rm -rf state/
uv run python agent6.py "Please remember that I'm working on a healthcare ML project focused on medical imaging."
cat state/memory.json
uv run python agent6.py "Recommend two public datasets that would be useful for my project."

uv run python agent6.py "Find the SQuAD dataset's official site and report: (1) the latest published version, (2) approximately how many training questions it contains, and (3) name one top-performing model from its leaderboard."

uv run python pop_validator.py
```

---

## The four target queries — captured terminal output

All five runs below were captured against a fresh `state/` on the developer's
machine; full transcripts (with timestamps) are in [`transcripts/`](transcripts/).

### Query A — multi-hop fact lookup (2 / 6 iters)

`uv run python agent6.py "What is the number of training images in the CIFAR-10 dataset, and how many classes does it contain?"`

```
[agent6] Query: What is the number of training images in the CIFAR-10 dataset, and how many classes does it contain?
[agent6] Memory at startup: profile=(empty), notes=0

--- Iteration 1 ---
[perceive] intent='The user is asking for two specific pieces of information about the CIFAR-10 dataset: the number of training images and the number of classes.' confidence=0.50 enough=False
           • search 'CIFAR-10 dataset number of training images number of classes'
[decide]   SearchAction: {"kind":"search","query":"CIFAR-10 dataset number of training images number of classes","max_results":5}
[action]   web_search [OK]: web_search('CIFAR-10 dataset number of training images number of classes') → 5 hits

--- Iteration 2 ---
[perceive] intent='The user wants to know the number of training images and the number of classes in the CIFAR-10 dataset.' confidence=0.90 enough=True
           • answer with: The CIFAR-10 dataset contains 50,000 training images and 10 classes.
[decide]   FinalAnswer: {"kind":"final","answer":"The CIFAR-10 dataset contains 50,000 training images and 10 classes.","sources":[...]}
[action]   final [OK]: The CIFAR-10 dataset contains 50,000 training images and 10 classes.

================ FINAL ANSWER ================
The CIFAR-10 dataset contains 50,000 training images and 10 classes.

Sources:
  - https://docs.ultralytics.com/datasets/classify/cifar10
  - https://en.wikipedia.org/wiki/CIFAR-10
  - https://nvsyashwanth.github.io/machinelearningmaster/cifar-10
  - https://medium.com/@masonthecount/classifying-the-cifar-10-dataset-with-transfer-learning-and-tensorflow-keras-237f4cbe5fd9
  - https://www.geeksforgeeks.org/deep-learning/cifar-10-image-classification-in-tensorflow
==============================================
```

### Query B — comparison (3 / 6 iters)

`uv run python agent6.py "Compare MNIST and CIFAR-10: how many training images does each have, and what are the image dimensions in pixels?"`

```
[agent6] Query: Compare MNIST and CIFAR-10: how many training images does each have, and what are the image dimensions in pixels?
[agent6] Memory at startup: profile=(empty), notes=0

--- Iteration 1 ---
[perceive] intent='The user wants to compare the MNIST and CIFAR-10 datasets based on their number of training images and image dimensions.' confidence=0.20 enough=False
           • search 'MNIST dataset training images image dimensions'
           • search 'CIFAR-10 dataset training images image dimensions'
[decide]   SearchAction: {"kind":"search","query":"MNIST dataset training images image dimensions","max_results":5}
[action]   web_search [OK]: web_search('MNIST dataset training images image dimensions') → 5 hits

--- Iteration 2 ---
[perceive] intent='...' confidence=0.20 enough=False
           • search 'CIFAR-10 dataset training images image dimensions'
[decide]   SearchAction: {"kind":"search","query":"CIFAR-10 dataset training images image dimensions","max_results":5}
[action]   web_search [OK]: web_search('CIFAR-10 dataset training images image dimensions') → 5 hits

--- Iteration 3 ---
[perceive] intent='...' confidence=0.90 enough=True
           • answer with: The MNIST dataset has 60,000 training images, each 28x28 pixels. The CIFAR-10 dataset has 50,000 training images, each 32x32 pixels.
[decide]   FinalAnswer: {"kind":"final","answer":"...","sources":[...]}
[action]   final [OK]

================ FINAL ANSWER ================
The MNIST dataset has 60,000 training images, each 28x28 pixels. The CIFAR-10 dataset has 50,000 training images, each 32x32 pixels.

Sources:
  - https://www.tensorflow.org/datasets/catalog/mnist
  - https://docs.ultralytics.com/datasets/classify/cifar10
  - https://ijrpr.com/uploads/V6ISSUE10/IJRPR54062.pdf
==============================================
```

### Query C — durable memory across two SEPARATE Python processes

#### Run 1 (2 / 4 iters) — write durable memory

`uv run python agent6.py "Please remember that I'm working on a healthcare ML project focused on medical imaging."`

```
[agent6] Query: Please remember that I'm working on a healthcare ML project focused on medical imaging.
[agent6] Memory at startup: profile=(empty), notes=0

--- Iteration 1 ---
[perceive] intent='The user wants to store information about their current project in memory.' confidence=0.50 enough=False
           • remember user_profile.project_type=healthcare ML
           • remember user_profile.subdomain=medical imaging
[decide]   RememberAction: {"kind":"remember","key":"user_profile","value":{"project_type":"healthcare ML","subdomain":"medical imaging"},"source_query":"Please remember that I'm working on a healthcare ML project focused on medical imaging."}
[action]   memory_remember [OK]: memory_remember('user_profile') persisted. user_profile={'project_type': 'healthcare ML', 'domain': None, 'subdomain': 'medical imaging', 'constraints': [], 'preferred_modalities': []}, notes=1.

--- Iteration 2 ---
[perceive] intent='The user wants to store information about their current project in memory.' confidence=0.90 enough=True
           • answer with: I have noted that you are working on a healthcare ML project focused on medical imaging.
[decide]   FinalAnswer: {"kind":"final","answer":"I have noted that you are working on a healthcare ML project focused on medical imaging.","sources":[]}
[action]   final [OK]: I have noted that you are working on a healthcare ML project focused on medical imaging.

================ FINAL ANSWER ================
I have noted that you are working on a healthcare ML project focused on medical imaging.
==============================================
```

After run 1, `state/memory.json` contains:

```json
{
  "schema_version": 1,
  "user_profile": {
    "project_type": "healthcare ML",
    "domain": null,
    "subdomain": "medical imaging",
    "constraints": [],
    "preferred_modalities": []
  },
  "notes": [
    {
      "key": "user_profile",
      "value": {
        "project_type": "healthcare ML",
        "subdomain": "medical imaging"
      },
      "created_at": "2026-05-23T02:20:18.846144",
      "source_query": "Please remember that I'm working on a healthcare ML project focused on medical imaging."
    }
  ],
  "last_updated": "2026-05-23T02:20:18.846144"
}
```

#### Run 2 (2 / 6 iters) — implicit recall + recommend (NEW PROCESS)

`uv run python agent6.py "Recommend two public datasets that would be useful for my project."`

The query does NOT say "based on what you remember about me" — the agent must
notice durable memory was loaded at startup and apply it autonomously. The
header line confirms the load happened from `state/memory.json` *before* the
loop began.

```
[agent6] Query: Recommend two public datasets that would be useful for my project.
[agent6] Memory at startup: profile={'project_type': 'healthcare ML', 'subdomain': 'medical imaging'}, notes=1

--- Iteration 1 ---
[perceive] intent='The user wants recommendations for two public datasets relevant to their healthcare ML project focused on medical imaging.' confidence=0.10 enough=False
           • search 'public medical imaging datasets for machine learning'
           • search 'common healthcare ML datasets'
           • search 'medical image analysis datasets'
[decide]   SearchAction: {"kind":"search","query":"public medical imaging datasets for machine learning","max_results":5}
[action]   web_search [OK]: web_search('public medical imaging datasets for machine learning') → 5 hits

--- Iteration 2 ---
[perceive] intent='The user wants recommendations for two public datasets useful for their healthcare ML project focused on medical imaging.' confidence=0.90 enough=True
           • answer with: The OASIS Datasets and CheXlocalize are two public medical imaging datasets that could be useful for your healthcare ML project. ...
[decide]   FinalAnswer: {"kind":"final","answer":"...","sources":[...]}
[action]   final [OK]

================ FINAL ANSWER ================
The OASIS Datasets and CheXlocalize are two public medical imaging datasets that could be useful for your healthcare ML project. OASIS contains brain scans, and CheXlocalize provides radiologist-annotated segmentation data on chest X-rays.

Sources:
  - https://encord.com/blog/best-free-datasets-for-healthcare
  - https://aimi.stanford.edu/data
==============================================
```

### Query D — deep synthesis with 3 facts (7 / 8 iters)

`uv run python agent6.py "Find the SQuAD dataset's official site and report: (1) the latest published version, (2) approximately how many training questions it contains, and (3) name one top-performing model from its leaderboard."`

```
================ FINAL ANSWER ================
The SQuAD dataset's official site is https://rajpurkar.github.io/SQuAD-explorer.
The latest published version is SQuAD 2.0. SQuAD 1.1 contains 100,000+
question-answer pairs, and SQuAD 2.0 combines these with over 50,000
unanswerable questions, totaling approximately 150,000+ questions.
Many top-performing models on the SQuAD 2.0 leaderboard are based on BERT.

Sources:
  - https://rajpurkar.github.io/SQuAD-explorer
  - https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1194/reports/default/15848195.pdf
==============================================
```

Full iteration-by-iteration trace is in [`transcripts/qD.log`](transcripts/qD.log).

### Iteration budget — every query within 2× expected

| Query | Path                                                  | Iters | Cap | Pass |
|-------|-------------------------------------------------------|-------|-----|------|
| A     | search → final                                        | 2     | 6   | ✅   |
| B     | search → search → final                               | 3     | 6   | ✅   |
| C-r1  | remember → final                                      | 2     | 4   | ✅   |
| C-r2  | (startup memory read) → search → final                | 2     | 6   | ✅   |
| D     | search → fetch → … → fetch → search → final           | 7     | 8   | ✅   |

---

## PoP — Perception Layer prompt + Validation JSON

### PERCEPTION_SYSTEM_PROMPT (exported from [`perception.py`](perception.py))

```text
You are the PERCEPTION layer of a four-layer cognitive agent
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
```

### PoP Validation JSON ([`pop/perception.json`](pop/perception.json))

Score: **8/8**.

```json
{
  "explicit_reasoning": true,
  "structured_output": true,
  "tool_separation": true,
  "conversation_loop": true,
  "instructional_framing": true,
  "internal_self_checks": true,
  "reasoning_type_awareness": true,
  "fallbacks": true,
  "overall_clarity": "Excellent. This prompt is exceptionally clear, robust, and well-structured for step-by-step reasoning within a cognitive agent architecture."
}
```

---

## PoP — Decision Layer prompt + Validation JSON

### DECISION_SYSTEM_PROMPT (exported from [`decision.py`](decision.py))

```text
You are the DECISION layer of a four-layer cognitive agent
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
```

### PoP Validation JSON ([`pop/decision.json`](pop/decision.json))

Score: **8/8**.

```json
{
  "explicit_reasoning": true,
  "structured_output": true,
  "tool_separation": true,
  "conversation_loop": true,
  "instructional_framing": true,
  "internal_self_checks": true,
  "reasoning_type_awareness": true,
  "fallbacks": true,
  "overall_clarity": "Excellent structure, clear instructions for reasoning, tool use, and output format. Strong emphasis on self-checks and error handling."
}
```

### PoP runner output

```
[pop] evaluating perception prompt …
[pop] wrote pop/perception.json  (score 8/8)
[pop] evaluating decision prompt …
[pop] wrote pop/decision.json  (score 8/8)

PROMPT        SCORE     OVERALL_CLARITY
--------------------------------------------------------------------------------
perception    8/8       Excellent. This prompt is exceptionally clear, robust, …
decision      8/8       Excellent structure, clear instructions for reasoning, …
```

---

## Notes / known gotchas

* **OpenRouter free-tier 50 RPD cap (per model) is enforced locally** inside
  the gateway (`router.py`'s `LIMITS["openrouter"]["rpd"] = 50`). The counter
  is in-memory — restart the gateway with `bash llm_gatewayV3/run.sh` to
  reset it. The actual OpenRouter account may have plenty of capacity.
* **Gemini 2.5 Flash via OpenRouter uses internal reasoning tokens** that
  count against `max_tokens`. Both perception and decision pass
  `reasoning="off"` and `max_tokens=4096` to keep JSON outputs intact.
* **Pydantic `oneOf`/`$defs` discriminated unions do not satisfy OpenAI
  strict-mode JSON-schema** through every provider. The agent uses a flat
  `DecisionResponse` shape (`kind` discriminator + flat optional fields) as
  the LLM's response_format, then converts to the typed `Action` union
  in-process — keeps the typed contract while avoiding the strict-mode
  failure path.
* **MCP `stdio_client` cancel-scope rules** — the SDK's `__aenter__` /
  `__aexit__` must run in the same async task. The agent enters
  `stdio_client(...) / ClientSession(...)` inline in `agent6.run_agent` and
  passes the live session to a stateless `ActionDispatcher`.
* **FastMCP splits list-typed tool returns into one `TextContent` per
  element**, but the full value is also available under
  `result.structuredContent.result`. `action.py:_tool_payload` reads from
  `structuredContent` first, falling back to the per-element `TextContent`
  list.

---

## YouTube demo

> _(to be recorded — runs Terminals 1 + 2 above end-to-end, including the
> Query C two-process memory roundtrip and the PoP validator at the end.)_
