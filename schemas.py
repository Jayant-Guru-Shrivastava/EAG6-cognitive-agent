"""Pydantic v2 contracts for every boundary in the four-layer agent."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------- memory


class UserProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_type: str | None = None
    domain: str | None = None
    subdomain: str | None = None
    constraints: list[str] = []
    preferred_modalities: list[str] = []


class MemoryNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    value: str | dict
    created_at: datetime
    source_query: str | None = None


class DurableMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = 1
    user_profile: UserProfile = Field(default_factory=UserProfile)
    notes: list[MemoryNote] = []
    last_updated: datetime | None = None


# ---------------------------------------------------------------- search / tool result


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = ""
    url: str = ""
    snippet: str = ""


class ToolResult(BaseModel):
    """Output of the action layer for one iteration. `summary` is what the
    perception/decision prompts read; `raw` preserves the full tool payload."""
    model_config = ConfigDict(extra="forbid")
    iteration: int
    tool: str
    ok: bool
    summary: str
    raw: dict | list | str | None = None
    error: str | None = None


# ---------------------------------------------------------------- perception


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: str = Field(description="What the user wants, in one sentence.")
    entities: list[str] = Field(
        default_factory=list,
        description="Key proper nouns / dataset names / versions / numbers from the query.",
    )
    candidate_next_actions: list[str] = Field(
        default_factory=list,
        description="2-4 short next-step suggestions for the decision layer.",
    )
    has_enough_to_answer: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    reasoning: str = ""


# ---------------------------------------------------------------- decision (action union + envelope)


class SearchAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["search"] = "search"
    query: str
    max_results: int = Field(default=5, ge=1, le=5)


class FetchAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fetch"] = "fetch"
    url: str


class RememberAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["remember"] = "remember"
    key: str
    value: str | dict
    source_query: str | None = None


class RecallAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["recall"] = "recall"
    key: str | None = None


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["final"] = "final"
    answer: str
    sources: list[str] = []


Action = Annotated[
    Union[SearchAction, FetchAction, RememberAction, RecallAction, FinalAnswer],
    Field(discriminator="kind"),
]


class DecisionEnvelope(BaseModel):
    """Internal representation: rationale + Action. Kept as a typed contract
    between layers in the codebase. NOT used as the LLM's response_format —
    discriminated unions with nested $defs trigger strict-mode validation
    failures on many providers. The decision LLM emits the flat
    `DecisionResponse` shape below, which the decision layer converts to
    an Action and wraps in this envelope."""
    model_config = ConfigDict(extra="forbid")
    rationale: str
    action: Action


class DecisionResponse(BaseModel):
    """Flat shape the decision LLM actually emits. One `kind` field selects
    which of the per-kind optional fields are read. Easier for any model to
    produce than a nested discriminated union, and `extra="ignore"` lets the
    LLM include unused fields without rejection."""
    model_config = ConfigDict(extra="ignore")
    rationale: str
    kind: Literal["search", "fetch", "remember", "recall", "final"]
    # search
    query: str | None = None
    max_results: int = 5
    # fetch
    url: str | None = None
    # remember + recall
    key: str | None = None
    value: str | dict | None = None
    source_query: str | None = None
    # final
    answer: str | None = None
    sources: list[str] = []


# ---------------------------------------------------------------- agent state


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


AnyAction = Union[SearchAction, FetchAction, RememberAction, RecallAction, FinalAnswer]


class AgentState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Query
    iteration: int = 0
    durable_memory: DurableMemory
    observations: list[Observation] = []
    actions: list[AnyAction] = []
    tool_results: list[ToolResult] = []
