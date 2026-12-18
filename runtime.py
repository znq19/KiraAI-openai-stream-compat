"""Runtime helpers shared by the plugin entry and its Provider components.

The plugin keeps its defaults in one small module so the Provider component
(loaded under ``plugins.<dir>.provider``) and ``main.py`` observe the same
configuration without importing each other.
"""

from __future__ import annotations

from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
PROVIDER_FORMAT = "openai-stream-compat"

DEFAULT_ENVELOPE_PATH = "data"
DEFAULT_CONTENT_PATH = "choices.0.message.content"
DEFAULT_REASONING_PATH = "choices.0.message.reasoning"
DEFAULT_TOOL_CALLS_PATH = "choices.0.message.tool_calls"
DEFAULT_USAGE_PATH = "usage"

# Plugin-level defaults (from the WebUI plugin config page; synced in initialize).
# Each model can still override the default mode in its own "bridge" section.
PLUGIN_CFG: dict = {"mode": "auto", "debug_log": False}


def cfg_get(cfg: dict, section: str, key: str, default=None):
    """Read a config field from either the sectioned or flat layout."""
    if not isinstance(cfg, dict):
        return default
    if section and isinstance(cfg.get(section), dict) and key in cfg[section]:
        return cfg[section][key]
    if key in cfg:
        return cfg[key]
    return default


def debug_enabled() -> bool:
    return bool(PLUGIN_CFG.get("debug_log", False))


def bridge_cfg(model) -> dict:
    mcfg = getattr(model, "model_config", None) or {}
    return mcfg.get("section_bridge") or {}


def bridge_mode(model) -> str:
    """Model-level section_bridge.mode first, then the plugin default."""
    return (
        bridge_cfg(model).get("mode")
        or PLUGIN_CFG.get("mode")
        or "auto"
    ).strip().lower()


def dig(obj, path_str):
    """Resolve 'a.b.c' / 'a.0.b' through dicts, objects and model_extra."""
    if not path_str:
        return None
    cur = obj
    for part in path_str.split("."):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            try:
                cur = cur[int(part)]
            except (TypeError, IndexError, KeyError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        elif getattr(cur, "model_extra", None) and isinstance(cur.model_extra, dict):
            cur = cur.model_extra.get(part)
        else:
            return None
        if cur is None:
            return None
    return cur


def to_dict(obj):
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:
            pass
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "__dict__"):
        return vars(obj)
    return None
