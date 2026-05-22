"""Durable memory: schema-owner and atomic IO.

The MCP subprocess is the single writer at runtime — it imports this module
and calls remember/forget via the new memory_* MCP tools. The agent process
imports this module only at startup (load_memory) to pre-load durable facts
into the first prompt. Both processes read/write the same JSON file via
POSIX-atomic os.replace, so the file is never seen in a half-written state.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from schemas import DurableMemory, MemoryNote, UserProfile

MEMORY_PATH = Path(__file__).parent / "state" / "memory.json"

_lock = threading.Lock()

_PROFILE_STR_SLOTS = ("project_type", "domain", "subdomain")
_PROFILE_LIST_SLOTS = ("constraints", "preferred_modalities")


def load_memory() -> DurableMemory:
    if not MEMORY_PATH.exists():
        return DurableMemory()
    try:
        return DurableMemory.model_validate_json(MEMORY_PATH.read_text(encoding="utf-8"))
    except (ValidationError, ValueError):
        return DurableMemory()


def _atomic_write(mem: DurableMemory) -> None:
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEMORY_PATH.with_suffix(".json.tmp")
    tmp.write_text(mem.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, MEMORY_PATH)


def _merge_profile(profile: UserProfile, value: dict) -> UserProfile:
    data = profile.model_dump()
    for slot in _PROFILE_STR_SLOTS:
        v = value.get(slot)
        if isinstance(v, str) and v.strip():
            data[slot] = v.strip()
    for slot in _PROFILE_LIST_SLOTS:
        v = value.get(slot)
        if isinstance(v, list):
            merged = list(data.get(slot, []))
            for item in v:
                if isinstance(item, str) and item not in merged:
                    merged.append(item)
            data[slot] = merged
    return UserProfile(**data)


def remember(key: str, value: str | dict, source_query: str | None = None) -> DurableMemory:
    with _lock:
        mem = load_memory()
        if isinstance(value, dict):
            mem.user_profile = _merge_profile(mem.user_profile, value)
        now = datetime.now()
        mem.notes.append(MemoryNote(
            key=key,
            value=value,
            created_at=now,
            source_query=source_query,
        ))
        mem.last_updated = now
        _atomic_write(mem)
        return mem


def recall(key: str | None = None) -> dict:
    mem = load_memory()
    if key is None:
        return {"found": True, "memory": mem.model_dump(mode="json")}
    matches = [n for n in mem.notes if n.key == key]
    if not matches:
        return {"found": False, "key": key, "memory": mem.model_dump(mode="json")}
    latest = matches[-1]
    return {
        "found": True,
        "key": key,
        "value": latest.value,
        "created_at": latest.created_at.isoformat(),
        "memory": mem.model_dump(mode="json"),
    }


def forget(key: str) -> DurableMemory:
    with _lock:
        mem = load_memory()
        mem.notes = [n for n in mem.notes if n.key != key]
        mem.last_updated = datetime.now()
        _atomic_write(mem)
        return mem
