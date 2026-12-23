"""Ask the brain to forget one child (Eye "Forget…" button).

The brain keeps the remembered facts in memory and writes them back, so Eye does
not edit them. It leaves a request file in the brain's data directory; the brain
carries it out when it starts (see brain: src/puppet/forget.py).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

REQUEST_FILE = "memory_reset.request"
_KEY_RE = re.compile(r"^(memory_namespace|memory_enabled|label)\s*:\s*(.*)$")


def child_key(name: str) -> str:
  return re.sub(r"[^\w-]+", "_", (name or "").strip().lower()) or "child"


def profile_child(profile_file: Path) -> Optional[dict[str, str]]:
  """The child a persona remembers: {"namespace", "name"}, or None if it keeps no memory."""
  values: dict[str, str] = {}
  try:
    for line in profile_file.read_text(encoding="utf-8").splitlines():
      m = _KEY_RE.match(line)  # top-level keys only (no indentation)
      if m:
        values[m.group(1)] = m.group(2).split(" #", 1)[0].strip().strip("'\"")
  except OSError:
    return None
  namespace = values.get("memory_namespace", "")
  if not namespace or values.get("memory_enabled", "true").lower() in ("false", "no", "0"):
    return None
  named = re.search(r"\(([^)]+)\)\s*$", values.get("label", ""))
  return {"namespace": namespace, "name": named.group(1) if named else namespace.capitalize()}


def _count(path: Path, key: str) -> int:
  try:
    data = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return 0
  items: Any = data.get(key) if isinstance(data, dict) else None
  return len(items) if isinstance(items, list) else 0


def memory_summary(brain_dir: Path, namespace: str) -> dict[str, Any]:
  """What a reset would delete for this child."""
  facts = 0
  try:
    buckets = json.loads((brain_dir / "memory.json").read_text(encoding="utf-8")).get("facts", {})
    facts = sum(len(v) for k, v in buckets.items() if child_key(k) == child_key(namespace))
  except (OSError, ValueError, AttributeError):
    pass
  name = f"read_{child_key(namespace)}.json"
  return {
    "facts": facts,
    "stories": _count(brain_dir / "stories" / name, "read"),
    "songs": _count(brain_dir / "songs" / name, "read"),
    "pending": namespace in pending_resets(brain_dir),
  }


def pending_resets(brain_dir: Path) -> list[str]:
  try:
    data = json.loads((brain_dir / REQUEST_FILE).read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return []
  names = data.get("namespaces") if isinstance(data, dict) else None
  return [str(n) for n in names] if isinstance(names, list) else []


def request_reset(brain_dir: Path, namespace: str) -> Path:
  """Leave the request for the brain (added to any request not yet carried out)."""
  names = pending_resets(brain_dir)
  if namespace not in names:
    names.append(namespace)
  path = brain_dir / REQUEST_FILE
  tmp = path.with_name(path.name + ".tmp")
  tmp.write_text(json.dumps({"namespaces": names}) + "\n", encoding="utf-8")
  tmp.replace(path)
  return path
