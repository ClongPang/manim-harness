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
    assert pos_fail == [] and neg_fail == []

    # Low VLM score (< 8) is also blocked by the strict quality gate
    pos_low, neg_low = extract_lessons_from_trace(
        prompt="Mediocre",
        history=history,
        final_code=code,
        final_vlm_score=6,
        status="succeeded",
    )
    assert pos_low == [] and neg_low == []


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


def test_distill_lessons_with_llm_and_fallback() -> None:
    from manim_harness.memory.episodic_memory import distill_lessons_with_llm

    class FakeDistiller:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.calls = 0

        def complete(self, messages, model: str):
            self.calls += 1
            return self.reply, 60, 40

    code = "from manim import *\nclass S(Scene):\n    def construct(self):\n        self.play(Create(Axes()))\n"
    history = [{"attempt": 1, "stage": "render", "success": False, "error_summary": "TypeError: bad arg"}]

    # Unconverged run must not call LLM at all
    skipped_llm = FakeDistiller("{}")
    pos, neg, pt, ct = distill_lessons_with_llm(skipped_llm, "m", "Plot", history, code, 9, "failed_max_retries")
    assert (pos, neg, pt, ct) == ([], [], 0, 0)
    assert skipped_llm.calls == 0

    # Valid JSON distillation produces generalized M+ / M- + tags
    good_json = """```json
    {
      "tags": ["updater_dynamic", "axes_plot"],
      "positive_pattern": "Bind dynamic arrows to always_redraw around a ValueTracker.",
      "negative_lessons": [{"error_type": "RENDER_ERROR", "lesson": "Pass explicit x_range tuple to Axes rather than x_min."}]
    }
    ```"""
    pos, neg, pt, ct = distill_lessons_with_llm(FakeDistiller(good_json), "m", "Plot curve", history, code, 9, "succeeded")
    assert (pt, ct) == (60, 40)
    assert len(pos) == 1
    assert "always_redraw" in pos[0]["pattern"]
    assert "updater_dynamic" in pos[0]["pattern"]
    assert len(neg) == 1
    assert neg[0]["error_type"] == "RENDER_ERROR"
    assert "x_range" in neg[0]["lesson"]

    # Invalid JSON falls back gracefully to deterministic extraction
    pos_fb, neg_fb, pt_fb, ct_fb = distill_lessons_with_llm(
        FakeDistiller("not json"), "m", "Plot curve", history, code, 9, "succeeded"
    )
    assert (pt_fb, ct_fb) == (60, 40)
    assert len(pos_fb) == 1 and len(neg_fb) == 1


def test_cross_topic_retrieval_via_manim_pattern_tags(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "cross_topic.db")
    bank.add_positive(
        topic="Elastic colliding blocks simulation",
        pattern="Bind DecimalNumber and Arrow to ValueTracker with always_redraw [pattern_updater_dynamic]",
        code_snippet="tracker = ValueTracker(0.0)",
        score=9,
    )
    # Different domain ("gradient descent") but shares dynamic updater mechanics
    hit = bank.retrieve(
        "Animate live ValueTracker tangent trajectory with always_redraw",
        top_k_pos=1,
        min_relevance=0.15,
    )
    assert len(hit.positives) == 1
    assert "always_redraw" in hit.positives[0].rule_or_pattern


def test_faiss_vector_search_persistence_and_prune(tmp_path: Path) -> None:
    def fake_embedder(text: str) -> list[float]:
        low = text.lower()
        if "spring" in low or "damping" in low or "oscillation" in low:
            return [1.0, 0.0, 0.0, 0.0]
        if "eigenvalue" in low or "determinant" in low:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    db_path = tmp_path / "faiss_mem.db"
    bank = DualChannelMemoryBank(db_path, embedder=fake_embedder)
    bank.add_positive(
        topic="Harmonic spring damping motion",
        pattern="Bind phase portrait arrow to ValueTracker",
        code_snippet="x = ValueTracker(1.0)",
        score=9,
    )
    bank.add_positive(
        topic="Matrix determinant shear",
        pattern="Apply NumberPlane.apply_matrix",
        code_snippet="plane.apply_matrix(m)",
        score=8,
    )
    assert bank.stats()["faiss_indexed_count"] == 2
    assert bank.index_path.is_file()

    # Zero lexical overlap ("oscillation" vs "Harmonic spring damping"), matched purely via Faiss!
    res = bank.retrieve("Visualize oscillation physics", top_k_pos=1, min_relevance=0.8)
    assert len(res.positives) == 1
    assert "Harmonic spring" in res.positives[0].topic

    # Reload from persisted .faiss index in a fresh instance
    reloaded = DualChannelMemoryBank(db_path, embedder=fake_embedder)
    assert reloaded.stats()["faiss_indexed_count"] == 2
    res2 = reloaded.retrieve("Visualize oscillation physics", top_k_pos=1, min_relevance=0.8)
    assert len(res2.positives) == 1
    assert "Harmonic spring" in res2.positives[0].topic

    # Prune and clear keep Faiss index synchronized
    assert reloaded.prune_stale(max_per_channel=1) == 1
    assert reloaded.stats()["faiss_indexed_count"] == 1
    reloaded.clear()
    assert reloaded.stats()["faiss_indexed_count"] == 0
    assert not reloaded.index_path.exists()


def test_utility_feedback_ranks_proven_memories_higher(tmp_path: Path) -> None:
    bank = DualChannelMemoryBank(tmp_path / "util.db")
    bad_id = bank.add_positive(
        topic="plot sine wave",
        pattern="Draw sine wave with static Dot",
        score=8,
    )
    good_id = bank.add_positive(
        topic="plot sine wave",
        pattern="Draw sine wave with Axes.plot and always_redraw",
        score=8,
    )
    bank.record_outcome([bad_id], succeeded=False)
    bank.record_outcome([bad_id], succeeded=False)
    bank.record_outcome([good_id], succeeded=True)
    bank.record_outcome([good_id], succeeded=True)

    res = bank.retrieve("plot sine wave", top_k_pos=2)
    assert [e.id for e in res.positives] == [good_id, bad_id]
    assert res.positives[0].used_success == 2
    assert res.positives[1].used_fail == 2


def test_faiss_concurrent_writes_and_reads_are_thread_safe(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def fake_embedder(text: str) -> list[float]:
        h = abs(hash(text)) % 97
        return [1.0, float(h % 7) + 0.1, float(h % 5) + 0.1, 0.5]

    db_path = tmp_path / "concurrent_faiss.db"
    bank = DualChannelMemoryBank(db_path, embedder=fake_embedder)

    def worker(idx: int) -> None:
        bank.add_positive(topic=f"topic_{idx}", pattern=f"pattern_{idx}", score=8)
        bank.add_negative(topic=f"topic_{idx}", error_type="RENDER_ERROR", lesson=f"lesson_{idx}")
        bank.retrieve(f"topic_{idx}", top_k_pos=2, top_k_neg=2, min_relevance=0.1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(24)))

    st = bank.stats()
    assert st["total_count"] == 48
    assert st["faiss_indexed_count"] == 48
    assert not bank.index_path.with_suffix(".faiss.tmp").exists()

    reloaded = DualChannelMemoryBank(db_path, embedder=fake_embedder)
    assert reloaded.stats()["faiss_indexed_count"] == 48
