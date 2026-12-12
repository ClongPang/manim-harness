"""Bilingual tokenization, Manim pattern tagging, and AST snippet compaction."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

_CJK_STOPWORDS = frozenset(
    {
        "的", "了", "和", "与", "在", "用", "将", "把", "是", "对", "中", "上", "下",
        "动画", "演示", "讲解", "展示", "一个", "过程", "实现", "绘制", "可视化",
    }
)

_STOPWORDS = frozenset(
    {
        "an",
        "and",
        "animate",
        "animation",
        "are",
        "as",
        "at",
        "be",
        "by",
        "create",
        "demonstrate",
        "draw",
        "for",
        "from",
        "illustrate",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "plot",
        "render",
        "scene",
        "show",
        "step",
        "that",
        "the",
        "this",
        "to",
        "using",
        "visualize",
        "with",
    }
)

_PATTERN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pattern_3d_scene", ("3d", "threedscene", "surface", "cube", "sphere", "camera", "elevation")),
    ("pattern_axes_plot", ("axes", "numberplane", "coordinate", "functiongraph", "plot", "curve")),
    (
        "pattern_updater_dynamic",
        (
            "updater",
            "valuetracker",
            "always_redraw",
            "tracedpath",
            "decimalnumber",
            "real-time",
            "live",
            "trajectory",
        ),
    ),
    (
        "pattern_matrix_transform",
        ("matrix", "eigen", "linear transformation", "determinant", "apply_matrix"),
    ),
    ("pattern_vector_arrow", ("vector", "arrow", "gradient", "tangent", "slope", "dot product")),
    ("pattern_calculus_area", ("integral", "riemann", "derivative", "taylor", "area under")),
    (
        "pattern_graph_network",
        ("neural", "backprop", "convolution", "attention", "network", "node", "edge"),
    ),
    (
        "pattern_formula_derivation",
        ("equation", "formula", "proof", "theorem", "mathtex", "derivation"),
    ),
    (
        "pattern_physics_motion",
        ("collision", "physics", "pendulum", "wave", "velocity", "momentum", "kinetic"),
    ),
    (
        "pattern_probability_dist",
        ("probability", "distribution", "bayes", "gaussian", "normal", "histogram"),
    ),
)

_LAYOUT_PRIORITY_MARKERS = (
    ".next_to",
    ".to_edge",
    ".to_corner",
    ".arrange",
    ".shift",
    ".move_to",
    ".align_to",
    "Axes",
    "NumberPlane",
    "ThreeDAxes",
    "VGroup",
    "ValueTracker",
    "always_redraw",
    "MathTex",
    "Transform",
    "set_camera_orientation",
    "add_fixed_in_frame_mobjects",
)


def _infer_manim_pattern_tags(text: str) -> list[str]:
    """Infer reusable Manim technical-pattern tags from prompt, lesson, or code text."""
    lower = text.lower()
    return [tag for tag, kws in _PATTERN_RULES if any(kw in lower for kw in kws)]


def _extract_terms(text: str) -> list[str]:
    terms: list[str] = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    for run in _CJK_SEQ_RE.findall(text):
        if len(run) == 1:
            if run not in _CJK_STOPWORDS:
                terms.append(run)
            continue
        for idx in range(len(run) - 1):
            gram = run[idx : idx + 2]
            if gram not in _CJK_STOPWORDS:
                terms.append(gram)
    terms.extend(_infer_manim_pattern_tags(text))
    return terms


def _tokenize_with_bigrams(text: str) -> Counter[str]:
    terms = _extract_terms(text)
    counts: Counter[str] = Counter(terms)
    ascii_tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    for idx in range(len(ascii_tokens) - 1):
        counts[f"{ascii_tokens[idx]}_{ascii_tokens[idx + 1]}"] += 1
    return counts


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _safe_fts_query(query: str) -> str:
    tokens = []
    seen: set[str] = set()
    for tok in _extract_terms(query):
        if tok not in seen:
            seen.add(tok)
            tokens.append(f'"{tok}"')
        if len(tokens) >= 16:
            break
    return " OR ".join(tokens)


def _summarize_manim_apis(code: str) -> list[str]:
    """Extract distinctive Manim classes/calls from Python source via AST."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name and name[0].isupper() and name not in seen:
                seen.add(name)
                found.append(name)
    return found[:8]


def _compact_snippet(code: str, max_lines: int = 14, max_chars: int = 520) -> str:
    all_lines = code.splitlines()
    body_lines: list[str] = []
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "construct" and node.body:
                start = node.body[0].lineno - 1
                end = getattr(node, "end_lineno", len(all_lines))
                body_lines = [ln.strip() for ln in all_lines[start:end] if ln.strip()]
                break
    except SyntaxError:
        pass

    if not body_lines:
        body_lines = [
            ln.strip()
            for ln in all_lines
            if ln.strip()
            and not ln.lstrip().startswith(("from manim", "import ", "class ", "def construct"))
        ]

    prioritized = [
        ln for ln in body_lines if any(marker in ln for marker in _LAYOUT_PRIORITY_MARKERS)
    ]
    chosen = prioritized[:max_lines] if len(prioritized) >= 4 else body_lines[:max_lines]
    joined = "\n".join(chosen)
    if len(joined) > max_chars:
        return joined[: max_chars - 3] + "..."
    return joined
