"""Unit tests for deterministic geometry bounding-box layout probe."""

from __future__ import annotations

from manim_harness.verify.layout_probe import (
    analyze_frame_snapshots,
    build_probe_wrapper_source,
    check_out_of_bounds,
    compute_overlap_ratio,
)


def test_compute_overlap_ratio_cases() -> None:
    assert compute_overlap_ratio((0, 0, 2, 2), (3, 3, 5, 5)) == 0.0
    assert compute_overlap_ratio((0, 0, 2, 2), (0, 0, 2, 2)) == 1.0
    assert compute_overlap_ratio((0, 0, 0, 2), (0, 0, 2, 2)) == 0.0
    # Box B (1x1) sits halfway inside Box A (4x4): intersection=0.5, min_area=1.0 -> 0.5
    assert compute_overlap_ratio((0, 0, 4, 4), (3.5, 1, 4.5, 2)) == 0.5


def test_check_out_of_bounds_gives_directional_shift() -> None:
    assert check_out_of_bounds((-2.0, -1.0, 2.0, 1.0)) is None

    right_clip = check_out_of_bounds((5.0, 0.0, 7.6, 1.0))
    assert right_clip is not None
    assert "shift LEFT" in right_clip

    top_left_clip = check_out_of_bounds((-7.5, 3.0, -5.0, 4.3))
    assert top_left_clip is not None
    assert "shift RIGHT" in top_left_clip
    assert "shift DOWN" in top_left_clip


def test_analyze_frame_snapshots_catches_overlap_and_ignores_background() -> None:
    snapshots = [
        {
            "step": 1,
            "objects": [
                {
                    "label": "Axes#1",
                    "is_text": False,
                    "is_background": True,
                    "box": [-8.0, -5.0, 8.0, 5.0],
                },
                {
                    "label": "Text('Title')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-2.0, 1.0, 2.0, 2.0],
                },
                {
                    "label": "MathTex('x^2')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-1.5, 1.2, 1.5, 1.9],
                },
            ],
        },
        {
            "step": 2,
            "objects": [
                {
                    "label": "Text('Title')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-2.0, 1.0, 2.0, 2.0],
                },
                {
                    "label": "MathTex('x^2')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-1.5, 1.2, 1.5, 1.9],
                },
            ],
        },
    ]

    result = analyze_frame_snapshots(snapshots)
    assert result.passed is False
    assert result.frames_checked == 2
    # Deduplicated across step 1 and step 2, and background Axes is ignored
    assert len(result.violations) == 1
    assert result.violations[0].type == "TEXT_OVERLAP"
    assert "MathTex('x^2')" in result.formatted_feedback


def test_analyze_frame_snapshots_clean_layout_passes() -> None:
    snapshots = [
        {
            "step": 1,
            "objects": [
                {
                    "label": "Text('Top Title')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-2.5, 2.8, 2.5, 3.5],
                },
                {
                    "label": "MathTex('E = mc^2')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-1.5, -0.5, 1.5, 0.5],
                },
                {
                    "label": "Square#1",
                    "is_text": False,
                    "is_background": False,
                    "box": [-1.0, -2.5, 1.0, -1.0],
                },
            ],
        }
    ]
    result = analyze_frame_snapshots(snapshots)
    assert result.passed is True
    assert result.violations == []


def test_build_probe_wrapper_source_compiles_cleanly() -> None:
    src = build_probe_wrapper_source("MyTestScene")
    compile(src, "_probe_wrapper.py", "exec")
    assert "from scene import MyTestScene as _OrigScene" in src
    assert "class MyTestScene(_OrigScene):" in src
    assert "layout_probe.json" in src


def test_text_on_curve_violation_and_boxed_text_allowed() -> None:
    snapshots = [
        {
            "step": 1,
            "objects": [
                {
                    "label": "FunctionGraph#1",
                    "is_text": False,
                    "is_background": False,
                    "is_curve_or_line": True,
                    "box": [-2.0, -1.0, 2.0, 1.0],
                },
                {
                    "label": "Square#2",
                    "is_text": False,
                    "is_background": False,
                    "is_curve_or_line": False,
                    "box": [-4.0, -2.0, -2.5, -0.5],
                },
                {
                    "label": "Text('Boxed')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-3.8, -1.6, -2.7, -0.9],
                },
                {
                    "label": "MathTex('y=x^2')",
                    "is_text": True,
                    "is_background": False,
                    "box": [-1.0, -0.4, 1.0, 0.4],
                },
            ],
        }
    ]
    # Disabled by default to avoid diagonal-line AABB false positives
    res_default = analyze_frame_snapshots(snapshots)
    assert res_default.passed is True

    # Still enforced when explicitly opted in
    res = analyze_frame_snapshots(snapshots, check_text_on_mobject=True)
    assert res.passed is False
    assert len(res.violations) == 1
    assert res.violations[0].type == "TEXT_ON_MOBJECT"
    assert res.violations[0].object_a == "MathTex('y=x^2')"
    assert res.violations[0].object_b == "FunctionGraph#1"


def test_dynamic_camera_frame_bounds() -> None:
    # MovingCameraScene panned right to x in [2, 16], so x=10.0 is in-bounds
    snapshots = [
        {
            "step": 1,
            "frame_bounds": [2.0, -4.0, 16.0, 4.0],
            "objects": [
                {
                    "label": "Text('Panned')",
                    "is_text": True,
                    "is_background": False,
                    "box": [9.0, -0.5, 11.0, 0.5],
                }
            ],
        }
    ]
    res = analyze_frame_snapshots(snapshots)
    assert res.passed is True
