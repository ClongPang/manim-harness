"""Unit tests for the SQLite FTS5 dual-channel episodic memory bank."""

from __future__ import annotations

from pathlib import Path

from manim_harness.memory.episodic_memory import (
    DualChannelMemoryBank,
    extract_lessons_from_trace,
)


def test_memory_bank_add_dedup_and_stats(tmp_path: Path) -> None:
    db = tmp_path / "mem.db"
    bank = DualChannelMemoryBank(db)

    id1 = bank.add_positive(
        topic="gradient descent",
        pattern="Use ValueTracker with always_redraw tangent line",
        code_snippet="tracker = ValueTracker(3.0)",
        score=9,
    )
    id2 = bank.add_positive(
        topic="gradient descent",
        pattern="Use ValueTracker with always_redraw tangent line",
        code_snippet="tracker = ValueTracker(3.0)",
        score=9,
    )
    assert id1 == id2

    neg_id = bank.add_negative(
        topic="gradient descent",
        error_type="LAYOUT_OVERLAP",
        lesson="Move tangent formula label UP by 0.5 units above Axes",
    )
    neg_dup = bank.add_negative(
        topic="gradient descent",
        error_type="LAYOUT_OVERLAP",
        lesson="Move tangent formula label UP by 0.5 units above Axes",
    )
    assert neg_id == neg_dup

    st = bank.stats()
    assert st["positive_count"] == 1
    assert st["negative_count"] == 1
    assert st["total_count"] == 2


def test_hybrid_retrieve_ranks_relevant_and_increments_hits(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    bank.add_positive(
        topic="bubble sort array animation",
        pattern="Group Square and Text inside VGroup for clean swaps",
        code_snippet="cell = VGroup(Square(), Text('4'))",
        score=9,
    )
    bank.add_positive(
        topic="3d saddle surface plot",
        pattern="Use ThreeDScene and ThreeDAxes with set_camera_orientation",
        code_snippet="self.set_camera_orientation(phi=70*DEGREES)",
        score=8,
    )
    bank.add_negative(
        topic="bubble sort labels",
        error_type="LAYOUT_OVERLAP",
        lesson="Separate status subtitle from title using next_to(title, DOWN, buff=0.3)",
    )
    bank.add_negative(
        topic="3d surface",
        error_type="PRECHECK",
        lesson="Use Create() instead of ShowCreation()",
    )

    retrieved = bank.retrieve("Animate bubble sort swaps with array labels", top_k_pos=1, top_k_neg=1)
    assert len(retrieved.positives) == 1
    assert "bubble sort" in retrieved.positives[0].topic
    assert len(retrieved.negatives) == 1
    assert retrieved.negatives[0].error_type == "LAYOUT_OVERLAP"
    assert "[M+ Positive Reference Patterns]" in retrieved.formatted_context
    assert "[M- Known Pitfalls to Avoid]" in retrieved.formatted_context

    assert bank.stats()["total_hits"] == 2


def test_extract_lessons_from_trace_succeeded_vs_failed() -> None:
    code = """
from manim import *

class DemoScene(Scene):
    def construct(self):
        ax = Axes()
        lbl = Text("Loss").to_edge(UP)
        self.play(Create(ax), Write(lbl))
"""
    history = [
        {
            "attempt": 1,
            "stage": "precheck",
            "success": False,
            "error_summary": "Deprecated Manim API `ShowCreation`",
        },
        {
            "attempt": 2,
            "stage": "render",
            "success": False,
            "layout_passed": False,
            "error_summary": "[TEXT_OVERLAP] Text('Loss') overlaps Axes label",
        },
        {
            "attempt": 3,
            "stage": "render",
            "success": True,
            "layout_passed": True,
        },
    ]

    pos, neg = extract_lessons_from_trace(
        prompt="Visualize gradient descent loss curve",
        history=history,
        final_code=code,
        final_vlm_score=9,
        status="succeeded",
    )
    assert len(pos) == 1
    assert "Axes" in pos[0]["pattern"]
    assert len(neg) == 2
    assert {n["error_type"] for n in neg} == {"PRECHECK", "LAYOUT_OVERLAP"}

    pos_fail, neg_fail = extract_lessons_from_trace(
        prompt="Broken",
        history=history,
        final_code=code,
        final_vlm_score=None,
        status="failed_max_retries",
    )
    assert pos_fail == [] and len(neg_fail) == 2


def test_prune_stale_and_clear(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    for i in range(5):
        bank.add_positive(topic=f"topic {i}", pattern=f"pattern {i}", score=8)
    assert bank.stats()["positive_count"] == 5

    removed = bank.prune_stale(max_per_channel=2)
    assert removed == 3
    assert bank.stats()["positive_count"] == 2

    bank.clear()
    assert bank.stats()["total_count"] == 0


def test_retrieve_blocks_unrelated_cross_domain_pollution(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem.db")
    bank.add_positive(
        topic="gradient descent on f(x) = x^2",
        pattern="Use ValueTracker with TangentLine on Axes",
        code_snippet="tracker = ValueTracker(3.5)",
        score=9,
    )
    bank.add_negative(
        topic="gradient descent on f(x) = x^2",
        error_type="VLM_VISUAL",
        lesson="Ensure tangent slope label stays above curve",
    )

    # Completely unrelated topic must be blocked by relevance gating
    res = bank.retrieve("Animate Breadth-First Search BFS graph traversal")
    assert res.positives == []
    assert res.negatives == []
    assert res.formatted_context == ""
    assert bank.stats()["total_hits"] == 0


def test_extract_lessons_strips_boilerplate_and_manim_log_noise() -> None:
    code = "from manim import *\nclass S(Scene):\n    def construct(self): pass\n"
    history = [
        {
            "attempt": 1,
            "stage": "vlm_review",
            "success": False,
            "error_summary": (
                "VLM visual review rejected the animation (score=4/10, min=7):\n"
                "- Tangent line obscures derivative label\n"
                "Fix suggestion: Move derivative label to upper right corner"
            ),
        },
        {
            "attempt": 2,
            "stage": "render",
            "success": False,
            "layout_passed": False,
            "error_summary": (
                "Deterministic geometry layout probe detected 1 layout issue(s) across 3 rest frame(s):\n"
                "- [OUT_OF_BOUNDS] Text('Matrix') exceeds safe frame. Fix: shift LEFT by 0.4 units."
            ),
        },
        {
            "attempt": 3,
            "stage": "render",
            "success": False,
            "error_summary": (
                "_wrapper/480p15/partial_movie_files/GeneratedScene/abc.mp4\n"
                "INFO Rendered partial\n"
            ),
        },
        {
            "attempt": 4,
            "stage": "render",
            "success": False,
            "error_summary": (
                "Traceback (most recent call last):\n"
                "  File '/work/scene.py', line 10, in construct\n"
                "TypeError: Axes.plot() got an unexpected keyword argument 'x_min'\n"
            ),
        },
    ]

    _, negatives = extract_lessons_from_trace(
        prompt="Visualize matrix transform",
        history=history,
        final_code=code,
        final_vlm_score=8,
        status="succeeded",
    )
    # Attempt 3 (pure log path noise) must be dropped; 3 real lessons kept
    assert len(negatives) == 3
    by_type = {n["error_type"]: n["lesson"] for n in negatives}
    assert "VLM visual review rejected" not in by_type["VLM_VISUAL"]
    assert "Tangent line obscures derivative label" in by_type["VLM_VISUAL"]
    assert "Deterministic geometry layout probe" not in by_type["LAYOUT_OOB"]
    assert "shift LEFT" in by_type["LAYOUT_OOB"]
    assert by_type["RENDER_ERROR"].startswith("TypeError: Axes.plot()")


def test_chinese_bilingual_memory_retrieval(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem_zh.db")
    bank.add_positive(
        topic="用动画讲解梯度下降在二次函数上的收敛过程",
        pattern="使用 ValueTracker 和 always_redraw 绘制切线与滚落点",
        code_snippet="tracker = ValueTracker(3.0)",
        score=9,
    )
    bank.add_negative(
        topic="梯度下降收敛",
        error_type="LAYOUT_OVERLAP",
        lesson="切线斜率公式标签需要放在坐标轴右上角避免遮挡曲线",
    )

    hit = bank.retrieve("讲解梯度下降收敛与切线斜率变化", top_k_pos=1, top_k_neg=1)
    assert len(hit.positives) == 1
    assert len(hit.negatives) == 1
    assert "ValueTracker" in hit.positives[0].rule_or_pattern

    miss = bank.retrieve("可视化冒泡排序数组元素交换过程")
    assert miss.positives == []
    assert miss.negatives == []


def test_compact_snippet_skips_boilerplate_headers() -> None:
    from manim_harness.memory.episodic_memory import _compact_snippet

    code = """from manim import *

class DemoScene(Scene):
    def construct(self):
        title = Text("Intro").to_edge(UP)
        ax = Axes(x_range=[-2, 2, 1])
        eq = MathTex(r"y = x^2").next_to(ax, DOWN)
        g = VGroup(ax, eq).arrange(DOWN, buff=0.4)
        self.play(Write(title), Create(g))
"""
    snippet = _compact_snippet(code)
    assert "from manim" not in snippet
    assert "class DemoScene" not in snippet
    assert ".to_edge(UP)" in snippet
    assert ".next_to(ax, DOWN)" in snippet


def test_retrieve_read_only_does_not_increment_hits(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "mem_ro.db")
    bank.add_positive(
        topic="gradient descent parabola",
        pattern="Use ValueTracker with TangentLine",
        code_snippet="tracker = ValueTracker(3.0)",
        score=9,
    )
    assert bank.stats()["total_hits"] == 0

    ro_res = bank.retrieve("gradient descent parabola", read_only=True)
    assert len(ro_res.positives) == 1
    assert bank.stats()["total_hits"] == 0

    rw_res = bank.retrieve("gradient descent parabola", read_only=False)
    assert len(rw_res.positives) == 1
    assert bank.stats()["total_hits"] == 1
