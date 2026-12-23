import json
from pathlib import Path

from memory_reset import REQUEST_FILE, memory_summary, pending_resets, profile_child, request_reset


def _profile(tmp_path: Path, text: str) -> Path:
  path = tmp_path / "de_2.yaml"
  path.write_text(text, encoding="utf-8")
  return path


def test_profile_child_reads_namespace_and_name(tmp_path: Path) -> None:
  path = _profile(
    tmp_path,
    "label: Deutsch · Elmo (Mia)\nmemory_enabled: true\nmemory_namespace: mia\n"
    "system_prompt: |\n  memory_namespace: not this one\n",
  )
  assert profile_child(path) == {"namespace": "mia", "name": "Mia"}


def test_profile_without_memory_has_no_child(tmp_path: Path) -> None:
  assert profile_child(_profile(tmp_path, "label: English · Marvin (Tom)\nmemory_enabled: false\n")) is None
  assert profile_child(_profile(tmp_path, "label: Deutsch\nmemory_enabled: false\nmemory_namespace: mia\n")) is None
  assert profile_child(tmp_path / "missing.yaml") is None


def test_summary_counts_what_would_be_deleted(tmp_path: Path) -> None:
  (tmp_path / "stories").mkdir()
  (tmp_path / "memory.json").write_text(
    json.dumps({"facts": {"mia": ["a", "b", "c"], "ben": ["x"]}}), encoding="utf-8"
  )
  (tmp_path / "stories" / "read_mia.json").write_text('{"read": ["001", "017"]}', encoding="utf-8")
  assert memory_summary(tmp_path, "mia") == {"facts": 3, "stories": 2, "songs": 0, "pending": False}
  assert memory_summary(tmp_path, "nobody") == {"facts": 0, "stories": 0, "songs": 0, "pending": False}


def test_request_reset_adds_to_a_pending_request(tmp_path: Path) -> None:
  request_reset(tmp_path, "mia")
  request_reset(tmp_path, "ben")
  request_reset(tmp_path, "mia")
  assert pending_resets(tmp_path) == ["mia", "ben"]
  assert json.loads((tmp_path / REQUEST_FILE).read_text(encoding="utf-8")) == {"namespaces": ["mia", "ben"]}
  assert memory_summary(tmp_path, "mia")["pending"] is True
