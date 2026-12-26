"""Finite, versioned vocabulary shared by tool outputs, event cards and UI."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "integrations/stream_agent/tool_capabilities.json"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load():
    registry = json.loads(PATH.read_text())
    if digest(registry["content"]) != registry["reference"]["contentHash"]:
        raise ValueError("工具选项注册表摘要不匹配")
    return registry
