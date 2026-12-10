"""Convert the official ManimBench (v1) test split into manim-harness benchmark JSON.

Source: https://huggingface.co/datasets/SuienR/ManimBench-v1 (CC BY-NC-SA 4.0)
Mirror: https://github.com/SuienS/manim-trainer (data/manim_sft_dataset_test_v2.parquet)

Usage:
    uv run --with pyarrow python scripts/import_manimbench_v1.py \
        --input path/to/manim_sft_dataset_test_v2.parquet \
        --output benchmarks/manim_bench_v1.json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

SOURCE_NAME = "SuienR/ManimBench-v1"
PARQUET_URL = (
    "https://raw.githubusercontent.com/SuienS/manim-trainer/main/data/"
    "manim_sft_dataset_test_v2.parquet"
)
DIFFICULTY_MAP = {"Basic": "easy", "Intermediate": "medium", "Advanced": "hard"}
MAX_CONCEPTS = 8

# Ordered: first matching bucket wins.
CATEGORY_RULES: list[tuple[str, set[str]]] = [
    (
        "3d_geometry",
        {
            "ThreeDScene", "ThreeDAxes", "Surface", "Sphere", "Torus", "Cube", "Prism",
            "Dodecahedron", "Icosahedron", "Octahedron", "Tetrahedron", "Polyhedron", "Cone",
            "Cylinder", "Arrow3D", "Line3D", "Dot3D", "ThreeDCamera",
        },
    ),
    (
        "camera_zoom",
        {"MovingCameraScene", "ZoomedScene", "MultiCamera", "ThreeDCamera"},
    ),
    (
        "graph_network",
        {"Graph", "DiGraph", "GenericGraph", "NeuralNetwork"},
    ),
    (
        "tables_matrices",
        {
            "Table", "MathTable", "MobjectTable", "DecimalTable", "IntegerTable", "Matrix",
            "DecimalMatrix", "IntegerMatrix", "MobjectMatrix",
        },
    ),
    (
        "plotting_axes",
        {
            "Axes", "NumberPlane", "PolarPlane", "ComplexPlane", "BarChart", "NumberLine",
            "FunctionGraph", "ParametricFunction", "ImplicitFunction", "CoordinateSystem",
            "get_graph", "plot", "VectorField", "ArrowVectorField", "StreamLines",
        },
    ),
    (
        "updater_motion",
        {
            "ValueTracker", "always_redraw", "add_updater", "UpdateFromFunc",
            "UpdateFromAlphaFunc", "TracedPath", "MoveAlongPath", "ComplexValueTracker",
            "DecimalNumber", "Variable",
        },
    ),
    (
        "transform_animation",
        {
            "Transform", "ReplacementTransform", "TransformMatchingTex",
            "TransformMatchingShapes", "CounterclockwiseTransform", "ClockwiseTransform",
            "ApplyComplexFunction", "ApplyPointwiseFunction", "ApplyMatrix", "ApplyFunction",
            "FadeTransform", "FadeToColor", "LaggedStart", "AnimationGroup", "Succession",
            "LaggedStartMap", "TransformFromCopy", "MoveToTarget", "Restore",
        },
    ),
    (
        "text_tex",
        {
            "MathTex", "Tex", "Text", "MarkupText", "Code", "Paragraph", "BulletedList",
            "Title", "Brace", "BraceLabel", "SingleStringMathTex", "Write", "Unwrite",
            "AddTextLetterByLetter", "RemoveTextLetterByLetter", "TypeWithCursor",
        },
    ),
    (
        "geometry",
        {
            "Circle", "Square", "Triangle", "Polygon", "RegularPolygon", "Arc", "Angle",
            "Line", "Arrow", "Vector", "Dot", "Ellipse", "Annulus", "Sector", "Polygram",
            "Rectangle", "RoundedRectangle", "Star", "DashedLine", "CubicBezier",
            "ArcBetweenPoints", "Elbow", "TangentLine", "Cutout", "AnnularSector",
        },
    ),
]
DEFAULT_CATEGORY = "animation"


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    out = re.sub(r"[^a-z0-9]+", "_", s2.lower()).strip("_")
    return out or "scene"


def extract_scene_name(tree: ast.AST, fallback: str) -> str:
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    for cls in classes:
        for base in cls.bases:
            base_name = (
                base.id
                if isinstance(base, ast.Name)
                else base.attr
                if isinstance(base, ast.Attribute)
                else ""
            )
            if base_name.endswith("Scene"):
                return cls.name
    return classes[0].name if classes else fallback


def extract_concepts(tree: ast.AST, exports: set[str]) -> list[str]:
    found: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        name: str | None = None
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Attribute):
            name = node.attr
        if not name or name not in exports or name.isupper():
            continue
        found.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), name))
    found.sort()
    ordered: list[str] = []
    for _, _, name in found:
        if name not in ordered:
            ordered.append(name)
        if len(ordered) >= MAX_CONCEPTS:
            break
    return ordered


def classify_category(tree: ast.AST, scene_name: str) -> str:
    identifiers: set[str] = {scene_name}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            identifiers.add(node.id)
        elif isinstance(node, ast.Attribute):
            identifiers.add(node.attr)
        elif isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Name):
                    identifiers.add(base.id)
    for category, keywords in CATEGORY_RULES:
        if identifiers & keywords:
            return category
    return DEFAULT_CATEGORY


def convert_rows(rows: list[dict[str, Any]], exports: set[str]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        code = str(row["Code"]).strip()
        tree = ast.parse(code)
        scene_name = extract_scene_name(tree, fallback=f"Task{idx:03d}")
        source_type = str(row["Type"]).strip()
        prompt = str(row.get("Reviewed Description") or "").strip()
        if not prompt or prompt == "None":
            prompt = str(row.get("Generated Description") or "").strip()
        tasks.append(
            {
                "id": f"mb{idx:03d}_{camel_to_snake(scene_name)}",
                "difficulty": DIFFICULTY_MAP[source_type],
                "category": classify_category(tree, scene_name),
                "prompt": prompt,
                "expected_concepts": extract_concepts(tree, exports),
                "source": SOURCE_NAME,
                "source_type": source_type,
                "scene_name": scene_name,
                "reference_code": code,
            }
        )
    return tasks


def load_rows(input_path: Path | None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    if input_path is None:
        tmp = Path(tempfile.mkdtemp()) / "manimbench_test.parquet"
        urllib.request.urlretrieve(PARQUET_URL, tmp)
        input_path = tmp
    return pq.read_table(str(input_path)).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/manim_bench_v1.json"))
    parser.add_argument(
        "--symbols",
        type=Path,
        default=Path("src/manim_harness/precheck/manim_symbols.json"),
    )
    args = parser.parse_args()

    exports = set(json.loads(args.symbols.read_text(encoding="utf-8"))["exports"])
    rows = [r for r in load_rows(args.input) if r.get("Split", "test") == "test"]
    tasks = convert_rows(rows, exports)

    assert len(tasks) == 100, f"expected 100 tasks, got {len(tasks)}"
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == len(ids), "duplicate task ids"
    assert all(re.fullmatch(r"[a-z0-9_]+", i) for i in ids), "invalid task id characters"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(tasks)} tasks to {args.output}")


if __name__ == "__main__":
    main()
