"""Prompt-of-Prompts validator.

Runs the perception and decision system prompts through the rubric in this.md
and writes the structured JSON verdict to pop/{perception,decision}.json.

Run:  uv run python pop_validator.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from decision import DECISION_SYSTEM_PROMPT
from gateway_client import LLM, OPENROUTER_MODEL, PROVIDER
from perception import PERCEPTION_SYSTEM_PROMPT

HERE = Path(__file__).parent
RUBRIC = (HERE / "this.md").read_text(encoding="utf-8")
OUT_DIR = HERE / "pop"
OUT_DIR.mkdir(exist_ok=True)


class PoPResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explicit_reasoning: bool
    structured_output: bool
    tool_separation: bool
    conversation_loop: bool
    instructional_framing: bool
    internal_self_checks: bool
    reasoning_type_awareness: bool
    fallbacks: bool
    overall_clarity: str


_BOOL_FIELDS = (
    "explicit_reasoning",
    "structured_output",
    "tool_separation",
    "conversation_loop",
    "instructional_framing",
    "internal_self_checks",
    "reasoning_type_awareness",
    "fallbacks",
)


_llm = LLM()


def _evaluate(prompt_text: str) -> PoPResult:
    user_msg = (
        "Please evaluate the following student-written prompt by the rubric above. "
        "Respond ONLY with the JSON structure described, no prose outside the JSON.\n\n"
        "----- BEGIN PROMPT -----\n"
        f"{prompt_text}\n"
        "----- END PROMPT -----"
    )
    resp = _llm.chat(
        prompt=user_msg,
        system=RUBRIC,
        provider=PROVIDER,
        model=OPENROUTER_MODEL,
        max_tokens=4096,
        temperature=0.2,
        reasoning="off",
        response_format={"type": "json_object"},
    )
    parsed = resp.get("parsed")
    if parsed is None:
        text = resp.get("text", "").strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"PoP evaluator returned non-JSON. Text: {text[:500]}") from e
    return PoPResult.model_validate(parsed)


def _score(r: PoPResult) -> str:
    n = sum(1 for f in _BOOL_FIELDS if getattr(r, f))
    return f"{n}/{len(_BOOL_FIELDS)}"


def main() -> int:
    rows: list[tuple[str, PoPResult]] = []
    for name, prompt_text in (
        ("perception", PERCEPTION_SYSTEM_PROMPT),
        ("decision", DECISION_SYSTEM_PROMPT),
    ):
        print(f"[pop] evaluating {name} prompt …", file=sys.stderr)
        result = _evaluate(prompt_text)
        out_path = OUT_DIR / f"{name}.json"
        out_path.write_text(json.dumps(result.model_dump(), indent=2), encoding="utf-8")
        print(f"[pop] wrote {out_path}  (score {_score(result)})", file=sys.stderr)
        rows.append((name, result))

    print("")
    print(f"{'PROMPT':<14}{'SCORE':<10}OVERALL_CLARITY")
    print("-" * 80)
    for name, r in rows:
        print(f"{name:<14}{_score(r):<10}{r.overall_clarity[:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
