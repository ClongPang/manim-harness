"""10ms local AST static precheck for generated Manim Community Edition code."""

from __future__ import annotations

import ast
import builtins
import difflib
import json
import time
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

_SYMBOLS_PATH = Path(__file__).with_name("manim_symbols.json")

_DEPRECATED_APIS: dict[str, str] = {
    "ShowCreation": "Use `Create(...)` instead of `ShowCreation(...)` in Manim CE.",
    "TextMobject": "Use `Text(...)` or `Tex(...)` instead of `TextMobject(...)`.",
    "TexMobject": "Use `MathTex(...)` or `Tex(...)` instead of `TexMobject(...)`.",
    "GraphScene": "Use `Scene` with `Axes(...)` instead of removed `GraphScene`.",
    "FadeInFrom": "Use `FadeIn(mob, shift=...)` instead of `FadeInFrom(...)`.",
    "FadeOutAndShift": "Use `FadeOut(mob, shift=...)` instead of `FadeOutAndShift(...)`.",
    "ShowCreationThenDestruction": "Use `ShowPassingFlash(...)` instead of `ShowCreationThenDestruction(...)`.",
    "get_graph": "Use `axes.plot(...)` instead of deprecated `axes.get_graph(...)`.",
    "InteractiveScene": "Use `Scene` or `ThreeDScene` in Manim CE (`InteractiveScene` is ManimGL-only).",
    "manim_imports_ext": "Use `from manim import *` instead of ManimGL `manim_imports_ext`.",
    "f_always": "Use `always_redraw(...)` or `mob.add_updater(...)` instead of ManimGL `f_always`.",
    "OldTex": "Use `MathTex(...)` or `Tex(...)` instead of `OldTex`.",
    "OldTexText": "Use `Tex(...)` or `Text(...)` instead of `OldTexText`.",
    "ApplyMethod": "Use `mob.animate.<method>(...)` instead of deprecated `ApplyMethod`.",
    "SmallDot": "Use `Dot(radius=0.04)` instead of ManimGL `SmallDot`.",
}

_FORBIDDEN_MODULES = {"subprocess", "urllib", "requests", "socket", "http.client"}
_FORBIDDEN_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "execv"),
    ("os", "execl"),
    ("shutil", "rmtree"),
}
_FORBIDDEN_BUILTINS = {"eval", "exec", "__import__"}


class PrecheckIssue(BaseModel):
    """Single static check finding."""

    code: str
    line: int
    message: str
    suggestion: str = ""


class PrecheckResult(BaseModel):
    """Result of running AST static precheck on a Manim script."""

    passed: bool
    issues: list[PrecheckIssue] = Field(default_factory=list)
    warnings: list[PrecheckIssue] = Field(default_factory=list)
    duration_ms: float = 0.0
    formatted_feedback: str = ""


@lru_cache(maxsize=2)
def _load_symbols(
    symbols_path: str,
) -> tuple[str, frozenset[str], dict[str, frozenset[str]]]:
    data = json.loads(Path(symbols_path).read_text(encoding="utf-8"))
    version = str(data.get("manim_version", "unknown"))
    exports = frozenset(data.get("exports", []))
    raw_members = data.get("class_members", {})
    class_members = {
        str(k): frozenset(str(m) for m in v) for k, v in raw_members.items() if isinstance(v, list)
    }
    return version, exports, class_members


def _extract_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _extract_target_names(target.value, out)


def _collect_local_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                    names.add(arg.arg)
                if args.vararg:
                    names.add(args.vararg.arg)
                if args.kwarg:
                    names.add(args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                names.add(arg.arg)
            if args.vararg:
                names.add(args.vararg.arg)
            if args.kwarg:
                names.add(args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                _extract_target_names(tgt, names)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            _extract_target_names(node.target, names)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _extract_target_names(item.optional_vars, names)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                names.add(node.name)
        elif isinstance(node, ast.comprehension):
            _extract_target_names(node.target, names)
        elif isinstance(node, ast.NamedExpr):
            names.add(node.target.id)
    return names


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _has_manim_star_import(tree: ast.Module) -> bool:
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "manim"
            and any(alias.name == "*" for alias in node.names)
        ):
            return True
    return False


class ManimASTPrechecker:
    """Fast static AST checker backed by exported Manim CE symbols."""

    def __init__(self, symbols_path: Path | None = None) -> None:
        path = str((symbols_path or _SYMBOLS_PATH).resolve())
        self.manim_version, self.manim_exports, self.class_members = _load_symbols(path)
        self._builtin_names = frozenset(dir(builtins))

    def check(self, code: str) -> PrecheckResult:
        """Run static checks on Python code and return structured feedback."""
        start = time.perf_counter()
        issues: list[PrecheckIssue] = []
        warnings: list[PrecheckIssue] = []

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            line = exc.lineno or 1
            issues.append(
                PrecheckIssue(
                    code="SYNTAX_ERROR",
                    line=line,
                    message=f"Python syntax error: {exc.msg}",
                    suggestion="Fix the invalid Python syntax before rendering.",
                )
            )
            return self._finish(issues, warnings, start)

        self._check_scene_definition(tree, issues)
        self._check_forbidden_calls(tree, issues)
        self._check_deprecated_apis(tree, issues)
        self._check_class_member_calls(tree, warnings)
        self._check_latex_braces(tree, issues)
        if _has_manim_star_import(tree):
            self._check_unknown_symbols(tree, issues)

        return self._finish(issues, warnings, start)

    def _infer_root_class(self, expr: ast.AST) -> str | None:
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id in self.class_members
        ):
            return expr.func.id
        return None

    def _check_class_member_calls(self, tree: ast.Module, warnings: list[PrecheckIssue]) -> None:
        var_types: dict[str, str] = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                inferred = self._infer_root_class(node.value)
                if inferred:
                    var_types[node.targets[0].id] = inferred

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
            ):
                var_name = node.func.value.id
                attr = node.func.attr
                if attr.startswith("_") or attr == "animate" or attr in _DEPRECATED_APIS:
                    continue
                cls_name = var_types.get(var_name)
                if not cls_name or cls_name not in self.class_members:
                    continue
                members = self.class_members[cls_name]
                if attr not in members:
                    matches = difflib.get_close_matches(attr, sorted(members), n=3, cutoff=0.55)
                    suggestion = (
                        f"Did you mean `{var_name}.{matches[0]}(...)`?"
                        if matches
                        else f"Check `{cls_name}` methods in Manim CE {self.manim_version}."
                    )
                    warnings.append(
                        PrecheckIssue(
                            code="UNKNOWN_METHOD",
                            line=node.lineno,
                            message=f"`{cls_name}` has no method `.{attr}(...)` in Manim CE {self.manim_version}.",
                            suggestion=suggestion,
                        )
                    )

    def _check_latex_braces(self, tree: ast.Module, issues: list[PrecheckIssue]) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _base_name(node.func) in {"MathTex", "Tex"}:
                for arg in node.args:
                    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                        continue
                    tex = arg.value
                    depth = 0
                    escaped = False
                    unbalanced = False
                    for ch in tex:
                        if escaped:
                            escaped = False
                            continue
                        if ch == "\\":
                            escaped = True
                            continue
                        if ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth < 0:
                                unbalanced = True
                                break
                    if unbalanced or depth != 0:
                        issues.append(
                            PrecheckIssue(
                                code="LATEX_SYNTAX",
                                line=node.lineno,
                                message=f"Unbalanced curly braces in {_base_name(node.func)}(...) LaTeX string.",
                                suggestion="Balance curly braces `{` and `}` inside the LaTeX string.",
                            )
                        )

    def _check_scene_definition(self, tree: ast.Module, issues: list[PrecheckIssue]) -> None:
        scene_classes: list[ast.ClassDef] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and any(
                _base_name(base).endswith("Scene") for base in node.bases
            ):
                scene_classes.append(node)

        if not scene_classes:
            issues.append(
                PrecheckIssue(
                    code="MISSING_SCENE",
                    line=1,
                    message="No Manim Scene subclass found.",
                    suggestion="Define a `class GeneratedScene(Scene):` with a `construct(self)` method.",
                )
            )
            return

        has_construct = any(
            isinstance(item, ast.FunctionDef) and item.name == "construct"
            for cls in scene_classes
            for item in cls.body
        )
        if not has_construct:
            issues.append(
                PrecheckIssue(
                    code="MISSING_SCENE",
                    line=scene_classes[0].lineno,
                    message=f"Scene class `{scene_classes[0].name}` is missing a `construct(self)` method.",
                    suggestion="Implement `def construct(self):` inside your Scene class.",
                )
            )

    def _check_forbidden_calls(self, tree: ast.Module, issues: list[PrecheckIssue]) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if alias.name in _FORBIDDEN_MODULES or top in _FORBIDDEN_MODULES:
                        issues.append(
                            PrecheckIssue(
                                code="FORBIDDEN_CALL",
                                line=node.lineno,
                                message=f"Forbidden network/process module import `{alias.name}`.",
                                suggestion="Remove external network or subprocess imports; scenes must be self-contained.",
                            )
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if node.module in _FORBIDDEN_MODULES or top in _FORBIDDEN_MODULES:
                    issues.append(
                        PrecheckIssue(
                            code="FORBIDDEN_CALL",
                            line=node.lineno,
                            message=f"Forbidden import from `{node.module}`.",
                            suggestion="Remove external network or subprocess imports.",
                        )
                    )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_BUILTINS:
                    issues.append(
                        PrecheckIssue(
                            code="FORBIDDEN_CALL",
                            line=node.lineno,
                            message=f"Forbidden dynamic execution call `{node.func.id}(...)`.",
                            suggestion="Write explicit Manim code without eval/exec/__import__.",
                        )
                    )
                elif isinstance(node.func, ast.Attribute):
                    dotted = _dotted_name(node.func)
                    parts = dotted.split(".")
                    if len(parts) >= 2 and (parts[0], parts[1]) in _FORBIDDEN_ATTR_CALLS:
                        issues.append(
                            PrecheckIssue(
                                code="FORBIDDEN_CALL",
                                line=node.lineno,
                                message=f"Forbidden OS/filesystem call `{dotted}(...)`.",
                                suggestion="Remove OS command execution or destructive filesystem calls.",
                            )
                        )
                    elif parts and parts[0] in _FORBIDDEN_MODULES:
                        issues.append(
                            PrecheckIssue(
                                code="FORBIDDEN_CALL",
                                line=node.lineno,
                                message=f"Forbidden module call `{dotted}(...)`.",
                                suggestion="Remove external network or subprocess calls.",
                            )
                        )

    def _check_deprecated_apis(self, tree: ast.Module, issues: list[PrecheckIssue]) -> None:
        seen: set[tuple[int, str]] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in _DEPRECATED_APIS:
                key = (node.lineno, node.id)
                if key not in seen:
                    seen.add(key)
                    issues.append(
                        PrecheckIssue(
                            code="DEPRECATED_API",
                            line=node.lineno,
                            message=f"Deprecated Manim API `{node.id}` is not supported in Manim CE {self.manim_version}.",
                            suggestion=_DEPRECATED_APIS[node.id],
                        )
                    )
            elif isinstance(node, ast.Attribute) and node.attr in _DEPRECATED_APIS:
                key = (node.lineno, node.attr)
                if key not in seen:
                    seen.add(key)
                    issues.append(
                        PrecheckIssue(
                            code="DEPRECATED_API",
                            line=node.lineno,
                            message=f"Deprecated Manim method `.{node.attr}(...)`.",
                            suggestion=_DEPRECATED_APIS[node.attr],
                        )
                    )

    def _check_unknown_symbols(self, tree: ast.Module, issues: list[PrecheckIssue]) -> None:
        local_names = _collect_local_names(tree)
        allowed = self._builtin_names | self.manim_exports | local_names
        export_list = list(self.manim_exports)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if name in _DEPRECATED_APIS or name in _FORBIDDEN_BUILTINS:
                    continue
                if name not in allowed:
                    matches = difflib.get_close_matches(name, export_list, n=3, cutoff=0.55)
                    suggestion = (
                        f"Did you mean: {', '.join(matches)}?"
                        if matches
                        else "Check Manim CE documentation for a valid class or function name."
                    )
                    issues.append(
                        PrecheckIssue(
                            code="UNKNOWN_SYMBOL",
                            line=node.lineno,
                            message=f"Unknown symbol `{name}(...)` is neither locally defined nor exported by Manim CE {self.manim_version}.",
                            suggestion=suggestion,
                        )
                    )

    def _finish(
        self, issues: list[PrecheckIssue], warnings: list[PrecheckIssue], start: float
    ) -> PrecheckResult:
        duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
        if not issues:
            return PrecheckResult(
                passed=True,
                issues=[],
                warnings=warnings,
                duration_ms=duration_ms,
                formatted_feedback="",
            )

        lines = [f"AST static precheck found {len(issues)} issue(s) before Docker rendering:"]
        for issue in issues:
            hint = f" Suggestion: {issue.suggestion}" if issue.suggestion else ""
            lines.append(f"- [{issue.code}] line {issue.line}: {issue.message}{hint}")

        return PrecheckResult(
            passed=False,
            issues=issues,
            warnings=warnings,
            duration_ms=duration_ms,
            formatted_feedback="\n".join(lines),
        )
