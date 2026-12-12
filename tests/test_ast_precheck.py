"""Unit tests for 10ms Manim AST static precheck."""

from __future__ import annotations

from pathlib import Path

from manim_harness.precheck.ast_checker import ManimASTPrechecker


def test_valid_modern_manim_passes_fast() -> None:
    checker = ManimASTPrechecker()
    code = """
from manim import *

class DemoScene(Scene):
    def construct(self):
        sq = Square(color=BLUE)
        title = Text("Hello Manim", font_size=36).to_edge(UP)
        eq = MathTex(r"a^2 + b^2 = c^2").next_to(sq, DOWN)
        self.play(Write(title), Create(sq))
        self.play(FadeIn(eq, shift=UP * 0.2))
        self.wait(0.5)
"""
    res = checker.check(code)
    assert res.passed is True, res.formatted_feedback
    assert res.issues == []
    assert res.duration_ms < 50.0


def test_catches_syntax_error_and_missing_scene() -> None:
    checker = ManimASTPrechecker()

    bad_syntax = "from manim import *\nclass S(Scene):\n    def construct(self)\n        pass\n"
    res1 = checker.check(bad_syntax)
    assert res1.passed is False
    assert res1.issues[0].code == "SYNTAX_ERROR"

    no_scene = "from manim import *\nx = 1 + 2\n"
    res2 = checker.check(no_scene)
    assert res2.passed is False
    assert any(i.code == "MISSING_SCENE" for i in res2.issues)

    no_construct = "from manim import *\nclass Empty(Scene):\n    pass\n"
    res3 = checker.check(no_construct)
    assert res3.passed is False
    assert any(i.code == "MISSING_SCENE" for i in res3.issues)


def test_catches_deprecated_manimgl_apis() -> None:
    checker = ManimASTPrechecker()
    code = """
from manim import *

class OldAPI(GraphScene):
    def construct(self):
        t = TextMobject("Hi")
        m = TexMobject("x^2")
        c = Circle()
        self.play(ShowCreation(c), FadeInFrom(t, UP))
        g = self.get_graph(lambda x: x**2)
"""
    res = checker.check(code)
    assert res.passed is False
    deprecated = [i for i in res.issues if i.code == "DEPRECATED_API"]
    assert len(deprecated) >= 5
    assert "Create" in res.formatted_feedback
    assert "MathTex" in res.formatted_feedback


def test_catches_unknown_symbol_with_suggestion() -> None:
    checker = ManimASTPrechecker()
    code = """
from manim import *

class HallucinatedScene(Scene):
    def construct(self):
        c = Circle()
        self.play(FancySparkleAnim(c))
        self.play(FadeInOut(c))
"""
    res = checker.check(code)
    assert res.passed is False
    unknowns = [i for i in res.issues if i.code == "UNKNOWN_SYMBOL"]
    assert len(unknowns) == 2
    assert any("FadeIn" in i.suggestion for i in unknowns)


def test_catches_forbidden_calls() -> None:
    checker = ManimASTPrechecker()
    code = """
import os
import subprocess
import urllib.request
from manim import *

class BadScene(Scene):
    def construct(self):
        os.system("ls")
        urllib.request.urlopen("https://example.com")
        subprocess.run(["echo", "hi"])
        eval("1+1")
"""
    res = checker.check(code)
    assert res.passed is False
    forbidden = [i for i in res.issues if i.code == "FORBIDDEN_CALL"]
    assert len(forbidden) >= 4


def test_no_false_positives_on_helpers_comprehensions_and_real_scene() -> None:
    checker = ManimASTPrechecker()
    code = """
import math
import numpy as np
from manim import *

def helper_box(val):
    return Square(side_length=1.0)

class CleanScene(Scene):
    def construct(self):
        def make_label(s):
            return Text(str(s))

        nums = [1, 2, 3]
        squares = [helper_box(x) for x in nums]
        labels = [make_label(i) for i in range(len(nums))]
        fn = lambda x: math.sin(x)
        arr = np.array([fn(0.5), 0.0, 0.0])
        self.play(*[Create(s) for s in squares], *[FadeIn(l) for l in labels])
"""
    res = checker.check(code)
    assert res.passed is True, res.formatted_feedback

    real_scene = Path(__file__).resolve().parent.parent / "outputs" / "run_108c303b" / "scene.py"
    if real_scene.exists():
        real_res = checker.check(real_scene.read_text(encoding="utf-8"))
        assert real_res.passed is True, real_res.formatted_feedback


def test_catches_unknown_method_on_known_class_and_latex_braces() -> None:
    checker = ManimASTPrechecker()
    code = r"""
from manim import *

class BadMethodsAndLatex(InteractiveScene):
    def construct(self):
        ax = Axes()
        curve = ax.plot_curv(lambda x: x**2)
        eq = MathTex(r"\frac{a}{b")
        self.play(Create(ax), Create(curve), Write(eq))
"""
    res = checker.check(code)
    assert res.passed is False
    codes = {i.code for i in res.issues}
    assert "DEPRECATED_API" in codes
    assert "LATEX_SYNTAX" in codes
    method_issue = next(i for i in res.warnings if i.code == "UNKNOWN_METHOD")
    assert "plot" in method_issue.suggestion


def test_unknown_method_is_advisory_and_chained_calls_are_not_guessed() -> None:
    checker = ManimASTPrechecker()
    typo = """
from manim import *
class Demo(Scene):
    def construct(self):
        ax = Axes()
        ax.plot_curv(lambda x: x**2)
"""
    result = checker.check(typo)
    assert result.passed is True
    assert result.issues == []
    assert [warning.code for warning in result.warnings] == ["UNKNOWN_METHOD"]

    chained = """
from manim import *
class Demo(Scene):
    def construct(self):
        curve = Axes().plot(lambda x: x**2)
        curve.get_function()
"""
    result = checker.check(chained)
    assert result.passed is True
    assert result.warnings == []
