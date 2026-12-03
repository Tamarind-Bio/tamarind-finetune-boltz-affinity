"""How a job's inputs reach the script: inputs.json, then the environment variable of the same name."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

INPUTS_JSON = Path("/app/inputs/inputs.json")


def inputs_json() -> dict:
    """The job's inputs as the platform wrote them (non-file settings and file lists; empty off the platform)."""
    path = Path(os.environ.get("TAMARIND_INPUTS_FILE") or INPUTS_JSON)
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def input_value(name: str, inputs: dict | None = None, default=None):
    """An input by name: `inputs` (default: inputs.json), then the environment variable of the same name
    (the prototype gotcha in tamarind-cli #56: non-file inputs may be missing from inputs.json)."""
    value = (inputs if inputs is not None else inputs_json()).get(name)
    if value in (None, "", "None"):
        value = os.environ.get(name)
    return default if value in (None, "", "None") else value


def as_path_list(value) -> list[str]:
    """A file-list input as a list of paths. The platform stages a list as a JSON array (in inputs.json and in the
    environment variable); a single path, or a directory of .a3m files, is also accepted."""
    if value in (None, "", "None"):
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v)]
    text = str(value).strip()
    if text.startswith("["):
        for parse in (json.loads, ast.literal_eval):
            try:
                parsed = parse(text)
            except (ValueError, SyntaxError):
                continue
            if isinstance(parsed, (list, tuple)):
                return [str(v) for v in parsed if str(v)]
    path = Path(text)
    if path.is_dir():
        return sorted(str(p) for p in path.glob("*.a3m"))
    return [text]


def single_path(value, what: str = "input file", error: type[Exception] = ValueError):
    """The one path of a single-file input, or None when absent.

    A single-file input arrives as a path string; a list input arrives as a JSON array. A one-element array (or a Python list) is
    unwrapped so a caller written for one file does not turn the other shape into "no file uploaded"; several files raise `error`."""
    if value in (None, "", "None"):
        return None
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value if str(v)]
    else:
        text = str(value).strip()
        items = None
        if text.startswith("["):
            for parse in (json.loads, ast.literal_eval):
                try:
                    parsed = parse(text)
                except (ValueError, SyntaxError):
                    continue
                if isinstance(parsed, (list, tuple)):
                    items = [str(v) for v in parsed if str(v)]
                    break
        if items is None:
            items = [text]
    if len(items) > 1:
        raise error(f"{what}: expected one file, got {len(items)}.")
    return items[0] if items else None
