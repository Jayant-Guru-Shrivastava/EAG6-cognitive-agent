"""Tiny wrapper that exposes the LLM gateway client to the agent code.

llm_gatewayV3/ is shipped as a flat directory (no __init__.py), so we add it
to sys.path once and re-export its LLM class.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

_HERE = Path(__file__).parent
load_dotenv(_HERE / ".env")

_GATEWAY_DIR = _HERE / "llm_gatewayV3"
# Append (not insert) so the project's own `schemas`/`client`/etc. modules
# always win over the gateway's same-named files.
if str(_GATEWAY_DIR) not in sys.path:
    sys.path.append(str(_GATEWAY_DIR))

# Use importlib to load the gateway's client.py directly under a unique
# module name. This avoids any possibility that `import client` collides
# with a future top-level module of the same name.
import importlib.util as _importlib_util  # noqa: E402
_spec = _importlib_util.spec_from_file_location(
    "_gateway_client", _GATEWAY_DIR / "client.py"
)
_module = _importlib_util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
LLM = _module.LLM

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash")
PROVIDER = "openrouter"

__all__ = ["LLM", "OPENROUTER_MODEL", "PROVIDER"]
