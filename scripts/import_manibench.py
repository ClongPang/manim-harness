"""Convert the ManiBench Pilot dataset (nabin2004/ManiBench, MIT) into manim-harness JSON.

Usage:
    python3 scripts/import_manibench.py \
        --input path/to/ManiBench_Pilot_Dataset.json \
        --output benchmarks/manibench_pilot.json
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

SOURCE_NAME = "nabin2004/ManiBench"
DATASET_URL = (
    "https://raw.githubusercontent.com/nabin2004/ManiBench/main/ManiBench_Pilot_Dataset.json"
)
MAX_CONCEPTS = 8


def slugify(text: str, max_len: int = 48) -> str:
    text = text.replace("π", "pi").replace("Π", "pi").lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:max_len].strip("_")


def map_difficulty(level: int) -> str:
    if level <= 2:
        return "easy"
    if level == 3:
        return "medium"
    return "hard"


def _clean_list(items: Any) -> list[str]:
    return [str(x).strip() for x in (items or []) if str(x).strip()]


def convert_problem(p: dict[str, Any]) -> dict[str, Any]:
    level = int(p.get("difficulty_level", 3))
    domains = _clean_list(p.get("domain"))
    first_domain = domains[0].replace("-", "_").lower() if domains else "mathematics"

    concepts: list[str] = []
    for tag in domains + _clean_list(p.get("category")):
        if tag not in concepts:
            concepts.append(tag)
    concepts = concepts[:MAX_CONCEPTS]

    events: list[str] = []
    for e in p.get("required_visual_events") or []:
        if isinstance(e, dict):
            desc = str(e.get("description", "")).strip()
            if desc:
                events.append(f"[CRITICAL] {desc}" if e.get("is_critical") else desc)
        elif str(e).strip():
            events.append(str(e).strip())

    notes = (p.get("version_conflict_notes") or {}).get("known_incompatibilities", [])
    intent = str(p.get("pedagogical_intent") or "").strip() or None

    pid = str(p["id"]).lower().replace("-", "_")
    return {
        "id": f"{pid}_{slugify(str(p['title']))}",
        "difficulty": map_difficulty(level),
        "category": first_domain,
        "prompt": str(p["full_prompt"]).strip(),
        "expected_concepts": concepts,
        "source": SOURCE_NAME,
        "source_type": f"level_{level}",
        "title": str(p["title"]).strip(),
        "pedagogical_intent": intent,
        "required_visual_events": events,
        "coverage_requirements": _clean_list(p.get("coverage_requirements")),
        "common_failure_modes": _clean_list(p.get("common_failure_modes")),
        "version_conflict_notes": _clean_list(notes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/manibench_pilot.json"))
    args = parser.parse_args()

    if args.input is not None:
        raw = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen(DATASET_URL, timeout=30) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

    tasks = [convert_problem(p) for p in raw["problems"]]
    assert len(tasks) == 12, f"expected 12 problems, got {len(tasks)}"
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == len(ids), "duplicate task ids"
    assert all(re.fullmatch(r"[a-z0-9_]+", i) for i in ids), "invalid id characters"
    assert all(t["prompt"] for t in tasks), "empty prompt"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(tasks)} tasks to {args.output}")


if __name__ == "__main__":
    main()
