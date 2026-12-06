"""Spec validation shared by the hub and its CLI, so the message a user reads locally is the
message the page shows. Deliberately dependency-free: `python3 sitecheck.py <file>` must work
anywhere, including a bare container with nothing installed.
"""
from __future__ import annotations

import json
from pathlib import Path

REQUIRED_MODEL_KEYS = ("slug", "task", "endpoint")


def validate(spec: dict) -> list[str]:
    problems: list[str] = []
    for key in ("slug", "title", "dataset", "models"):
        if key not in spec:
            problems.append(f"missing {key!r}")
    if problems:
        return problems
    if not isinstance(spec["models"], list) or not spec["models"]:
        return ["models must be a non-empty list"]
    if "name" not in spec.get("dataset", {}):
        problems.append("dataset.name missing")
    for i, model in enumerate(spec["models"]):
        where = f"models[{i}]"
        for key in REQUIRED_MODEL_KEYS:
            if key not in model:
                problems.append(f"{where} missing {key!r}")
        ep = model.get("endpoint") or {}
        if not ep.get("service"):
            problems.append(f"{where}.endpoint.service missing")
        fields = model.get("fields") or []
        if not fields:
            problems.append(f"{where}.fields missing (the form needs at least one input)")
        for f in fields:
            if f.get("type") == "select" and not f.get("options"):
                problems.append(f"{where}.fields[{f.get('name')}] is a select with no options")
        if "base_row" in model and not isinstance(model["base_row"], dict):
            problems.append(f"{where}.base_row must be an object")
        for metric in model.get("metrics") or []:
            if "why" not in metric:
                problems.append(f"{where}.metrics[{metric.get('key')}] has no 'why' — R5 forbids a "
                                "bare metrics dump")
    return problems


def check_file(path: str | Path) -> list[str]:
    path = Path(path)
    try:
        spec = json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        return [f"{type(exc).__name__}: {exc}"]
    problems = validate(spec)
    directory_slug = path.parent.parent.name  # <slug>/ui/site.json
    if problems:
        return problems
    if spec.get("slug") and spec["slug"] != directory_slug:
        problems.append(f"slug {spec['slug']!r} does not match the directory {directory_slug!r}")
    return problems


if __name__ == "__main__":  # pragma: no cover - CLI
    import sys

    failed = False
    for target in sys.argv[1:] or sorted(Path("experiments").glob("*/ui/site.json")):
        problems = check_file(target)
        if problems:
            failed = True
            print(f"FAIL {target}")
            for p in problems:
                print(f"  - {p}")
        else:
            print(f"ok   {target}")
    raise SystemExit(1 if failed else 0)
