"""Deterministic geometry bounding-box probe for Manim rest frames."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_FRAME_HALF_W = 7.05
DEFAULT_FRAME_HALF_H = 3.95


class LayoutViolation(BaseModel):
    """Single deterministic geometric layout violation."""

    type: Literal["OUT_OF_BOUNDS", "TEXT_OVERLAP", "TEXT_ON_MOBJECT"]
    step: int
    object_a: str
    object_b: str = ""
    overlap_ratio: float = 0.0
    detail: str
    suggestion: str


class LayoutProbeResult(BaseModel):
    """Aggregated layout verification result across all rest frames."""

    passed: bool
    frames_checked: int = 0
    violations: list[LayoutViolation] = Field(default_factory=list)
    formatted_feedback: str = ""


def compute_overlap_ratio(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Return intersection area divided by min(area_a, area_b) for two AABBs."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    min_area = min(area_a, area_b)
    if min_area <= 1e-9:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    return inter_area / min_area


def check_out_of_bounds(
    box: tuple[float, float, float, float],
    frame_half_w: float = DEFAULT_FRAME_HALF_W,
    frame_half_h: float = DEFAULT_FRAME_HALF_H,
    margin: float = 0.05,
    frame_bounds: tuple[float, float, float, float] | None = None,
) -> str | None:
    """Return directional shift suggestion if a box exceeds safe frame bounds."""
    xmin, ymin, xmax, ymax = box
    if frame_bounds is not None:
        b_xmin, b_ymin, b_xmax, b_ymax = frame_bounds
        left_limit = b_xmin + margin
        right_limit = b_xmax - margin
        bottom_limit = b_ymin + margin
        top_limit = b_ymax - margin
    else:
        left_limit = -(frame_half_w - margin)
        right_limit = frame_half_w - margin
        bottom_limit = -(frame_half_h - margin)
        top_limit = frame_half_h - margin

    shifts: list[str] = []
    if xmin < left_limit:
        shifts.append(f"shift RIGHT by {(left_limit - xmin):.2f} units")
    if xmax > right_limit:
        shifts.append(f"shift LEFT by {(xmax - right_limit):.2f} units")
    if ymin < bottom_limit:
        shifts.append(f"shift UP by {(bottom_limit - ymin):.2f} units")
    if ymax > top_limit:
        shifts.append(f"shift DOWN by {(ymax - top_limit):.2f} units")

    if not shifts:
        return None
    return " and ".join(shifts) + " (or scale down)"


def _suggest_separation(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
    label_a: str,
    label_b: str,
) -> str:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    cy_a = (ay1 + ay2) * 0.5
    cy_b = (by1 + by2) * 0.5
    cx_a = (ax1 + ax2) * 0.5
    cx_b = (bx1 + bx2) * 0.5

    overlap_y = max(0.0, min(ay2, by2) - max(ay1, by1))
    overlap_x = max(0.0, min(ax2, bx2) - max(ax1, bx1))

    if overlap_y <= overlap_x or abs(cy_b - cy_a) >= 0.05:
        delta = overlap_y + 0.30
        direction = "UP" if cy_b >= cy_a else "DOWN"
        return f"Move `{label_b}` {direction} by ~{delta:.2f} units (or use `.next_to(...)` with larger `buff`)."

    delta = overlap_x + 0.30
    direction = "RIGHT" if cx_b >= cx_a else "LEFT"
    return f"Move `{label_b}` {direction} by ~{delta:.2f} units (or use `.next_to(...)` with larger `buff`)."


def analyze_frame_snapshots(
    snapshots: list[dict],
    overlap_threshold: float = 0.15,
    max_reported: int = 6,
    text_mobject_threshold: float = 0.25,
    check_text_on_mobject: bool = False,
) -> LayoutProbeResult:
    """Analyze frame bounding-box snapshots for out-of-bounds and overlap issues."""
    violations: list[LayoutViolation] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for frame in snapshots:
        step = int(frame.get("step", 0))
        objects = frame.get("objects", [])
        raw_fb = frame.get("frame_bounds")
        frame_bounds = (
            tuple(float(v) for v in raw_fb)
            if isinstance(raw_fb, (list, tuple)) and len(raw_fb) == 4
            else None
        )
        bounds_label = (
            f"[{frame_bounds[0]:.1f}, {frame_bounds[2]:.1f}] x [{frame_bounds[1]:.1f}, {frame_bounds[3]:.1f}]"
            if frame_bounds is not None
            else "[-7.0, 7.0] x [-3.9, 3.9]"
        )
        fg_objects = [obj for obj in objects if not obj.get("is_background", False)]

        for obj in fg_objects:
            box = tuple(float(v) for v in obj["box"])
            label = str(obj.get("label", "Mobject"))
            oob_hint = check_out_of_bounds(box, frame_bounds=frame_bounds)
            if oob_hint is not None:
                key = ("OUT_OF_BOUNDS", label, "")
                if key not in seen_keys:
                    seen_keys.add(key)
                    violations.append(
                        LayoutViolation(
                            type="OUT_OF_BOUNDS",
                            step=step,
                            object_a=label,
                            detail=(
                                f"`{label}` bounding box {[round(v, 2) for v in box]} "
                                f"exceeds safe frame {bounds_label} at animation step {step}."
                            ),
                            suggestion=f"Adjust `{label}`: {oob_hint}.",
                        )
                    )

        text_objects = [obj for obj in fg_objects if obj.get("is_text", False)]
        for i in range(len(text_objects)):
            for j in range(i + 1, len(text_objects)):
                obj_a = text_objects[i]
                obj_b = text_objects[j]
                box_a = tuple(float(v) for v in obj_a["box"])
                box_b = tuple(float(v) for v in obj_b["box"])
                ratio = compute_overlap_ratio(box_a, box_b)
                if ratio > overlap_threshold:
                    label_a = str(obj_a.get("label", "TextA"))
                    label_b = str(obj_b.get("label", "TextB"))
                    pair = tuple(sorted((label_a, label_b)))
                    key = ("TEXT_OVERLAP", pair[0], pair[1])
                    if key not in seen_keys:
                        seen_keys.add(key)
                        violations.append(
                            LayoutViolation(
                                type="TEXT_OVERLAP",
                                step=step,
                                object_a=label_a,
                                object_b=label_b,
                                overlap_ratio=round(ratio, 3),
                                detail=(
                                    f"`{label_a}` overlaps `{label_b}` by {ratio:.0%} "
                                    f"at animation step {step}."
                                ),
                                suggestion=_suggest_separation(box_a, box_b, label_a, label_b),
                            )
                        )

        if check_text_on_mobject:
            curve_objects = [
                obj for obj in fg_objects if not obj.get("is_text", False) and obj.get("is_curve_or_line", False)
            ]
            for t_obj in text_objects:
                t_box = tuple(float(v) for v in t_obj["box"])
                t_label = str(t_obj.get("label", "Text"))
                for m_obj in curve_objects:
                    m_box = tuple(float(v) for v in m_obj["box"])
                    ratio = compute_overlap_ratio(t_box, m_box)
                    if ratio > text_mobject_threshold:
                        m_label = str(m_obj.get("label", "Mobject"))
                        key = ("TEXT_ON_MOBJECT", t_label, m_label)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            violations.append(
                                LayoutViolation(
                                    type="TEXT_ON_MOBJECT",
                                    step=step,
                                    object_a=t_label,
                                    object_b=m_label,
                                    overlap_ratio=round(ratio, 3),
                                    detail=(
                                        f"`{t_label}` overlaps curve/line `{m_label}` by {ratio:.0%} "
                                        f"at animation step {step}."
                                    ),
                                    suggestion=_suggest_separation(m_box, t_box, m_label, t_label),
                                )
                            )

    if not violations:
        return LayoutProbeResult(
            passed=True,
            frames_checked=len(snapshots),
            violations=[],
            formatted_feedback="",
        )

    capped = violations[:max_reported]
    lines = [
        (
            f"Deterministic geometry layout probe detected {len(violations)} layout issue(s) "
            f"across {len(snapshots)} rest frame(s):"
        )
    ]
    for v in capped:
        lines.append(f"- [{v.type}] {v.detail} Fix: {v.suggestion}")
    if len(violations) > max_reported:
        lines.append(f"- ... and {len(violations) - max_reported} more issue(s).")

    return LayoutProbeResult(
        passed=False,
        frames_checked=len(snapshots),
        violations=violations,
        formatted_feedback="\n".join(lines),
    )


def build_probe_wrapper_source(scene_name: str) -> str:
    """Generate wrapper script that hooks Scene.play/wait to capture rest-frame AABBs."""
    return f'''"""Auto-generated layout probe wrapper for scene `{scene_name}`."""

from __future__ import annotations

import atexit
import json
from pathlib import Path
import manim

_BACKGROUND_CLASSES = {{
    "Axes",
    "NumberPlane",
    "ComplexPlane",
    "ThreeDAxes",
    "CoordinateSystem",
    "BackgroundRectangle",
    "FullScreenRectangle",
    "ScreenRectangle",
    "NumberLine",
    "Surface",
}}

_TEXT_CLASSES = {{
    "Text",
    "MathTex",
    "Tex",
    "MarkupText",
    "DecimalNumber",
    "Integer",
    "SingleStringMathTex",
}}

_CONTAINER_CLASSES = {{
    "VGroup",
    "Group",
    "Table",
    "MathTable",
    "MobjectTable",
    "DecimalTable",
    "IntegerTable",
    "Matrix",
    "DecimalMatrix",
    "IntegerMatrix",
    "MobjectMatrix",
    "BraceLabel",
    "Title",
    "BulletedList",
}}
_CURVE_LINE_CLASSES = {{
    "Line",
    "DashedLine",
    "Arrow",
    "DoubleArrow",
    "Vector",
    "Arc",
    "CurvedArrow",
    "ParametricFunction",
    "FunctionGraph",
    "ImplicitFunction",
    "TangentLine",
}}
_PROBE_PATH = Path("/work/layout_probe.json")
_LATEST_SNAPSHOTS: list[dict] = []


def _extract_text_preview(mob) -> str:
    for attr in ("original_text", "tex_string", "text"):
        val = getattr(mob, attr, None)
        if isinstance(val, str) and val.strip():
            cleaned = " ".join(val.strip().split())
            if len(cleaned) > 36:
                cleaned = cleaned[:33] + "..."
            return f"{{type(mob).__name__}}({{cleaned!r}})"
    return type(mob).__name__


def _has_nested_text(mob) -> bool:
    for child in getattr(mob, "submobjects", None) or []:
        if type(child).__name__ in _TEXT_CLASSES or _has_nested_text(child):
            return True
    return False


def _collect_boxes(mob, out: list[dict], counter: list[int]) -> None:
    cls_name = type(mob).__name__
    if cls_name in _BACKGROUND_CLASSES:
        return

    if cls_name in _TEXT_CLASSES:
        try:
            if len(mob.get_all_points()) == 0:
                return
            w = float(mob.width)
            h = float(mob.height)
            if w < 1e-4 or h < 1e-4:
                return
            xmin = float(mob.get_left()[0])
            xmax = float(mob.get_right()[0])
            ymin = float(mob.get_bottom()[1])
            ymax = float(mob.get_top()[1])
            out.append(
                {{
                    "label": _extract_text_preview(mob),
                    "is_text": True,
                    "is_background": False,
                    "box": [xmin, ymin, xmax, ymax],
                }}
            )
        except Exception:
            return
        return

    submobs = getattr(mob, "submobjects", None) or []
    if submobs and (cls_name in _CONTAINER_CLASSES or _has_nested_text(mob)):
        for child in submobs:
            _collect_boxes(child, out, counter)
        return

    try:
        if len(mob.get_all_points()) == 0:
            return
        w = float(mob.width)
        h = float(mob.height)
        if w < 1e-4 or h < 1e-4:
            return
        fill_op = getattr(mob, "fill_opacity", 1.0)
        stroke_op = getattr(mob, "stroke_opacity", 1.0)
        if isinstance(fill_op, (int, float)) and isinstance(stroke_op, (int, float)):
            if fill_op <= 0.01 and stroke_op <= 0.01:
                return
        xmin = float(mob.get_left()[0])
        xmax = float(mob.get_right()[0])
        ymin = float(mob.get_bottom()[1])
        ymax = float(mob.get_top()[1])
        counter[0] += 1
        is_curve = (
            cls_name in _CURVE_LINE_CLASSES
            or cls_name.endswith("Line")
            or cls_name.endswith("Arrow")
        )
        out.append(
            {{
                "label": f"{{cls_name}}#{{counter[0]}}",
                "is_text": False,
                "is_background": False,
                "is_curve_or_line": is_curve,
                "box": [xmin, ymin, xmax, ymax],
            }}
        )
    except Exception:
        return


def _snapshot_scene(scene_obj) -> None:
    snapshots = getattr(scene_obj, "_probe_snapshots", None)
    if snapshots is None:
        snapshots = []
        setattr(scene_obj, "_probe_snapshots", snapshots)
    step = len(snapshots) + 1
    objects: list[dict] = []
    counter = [0]

    is_3d = isinstance(scene_obj, manim.ThreeDScene)
    if is_3d:
        mobs = getattr(getattr(scene_obj, "camera", None), "fixed_in_frame_mobjects", []) or []
    else:
        mobs = getattr(scene_obj, "mobjects", []) or []

    for mob in mobs:
        _collect_boxes(mob, objects, counter)

    snap = {{"step": step, "objects": objects}}
    cam_frame = getattr(getattr(scene_obj, "camera", None), "frame", None)
    if not is_3d and cam_frame is not None:
        try:
            cx, cy = float(cam_frame.get_center()[0]), float(cam_frame.get_center()[1])
            fw, fh = float(cam_frame.width), float(cam_frame.height)
            if fw > 0.1 and fh > 0.1:
                snap["frame_bounds"] = [cx - fw * 0.5, cy - fh * 0.5, cx + fw * 0.5, cy + fh * 0.5]
        except Exception:
            pass
    snapshots.append(snap)
    _LATEST_SNAPSHOTS.clear()
    _LATEST_SNAPSHOTS.extend(snapshots)


def _flush_probe() -> None:
    try:
        _PROBE_PATH.write_text(json.dumps(_LATEST_SNAPSHOTS), encoding="utf-8")
    except Exception:
        pass


_orig_play = manim.Scene.play
_orig_wait = manim.Scene.wait
_orig_tear_down = manim.Scene.tear_down


def _wrapped_play(self, *args, **kwargs):
    res = _orig_play(self, *args, **kwargs)
    _snapshot_scene(self)
    return res


def _wrapped_wait(self, *args, **kwargs):
    res = _orig_wait(self, *args, **kwargs)
    _snapshot_scene(self)
    return res


def _wrapped_tear_down(self, *args, **kwargs):
    _flush_probe()
    return _orig_tear_down(self, *args, **kwargs)


manim.Scene.play = _wrapped_play
manim.Scene.wait = _wrapped_wait
manim.Scene.tear_down = _wrapped_tear_down
atexit.register(_flush_probe)

from scene import {scene_name} as _OrigScene  # noqa: E402


class {scene_name}(_OrigScene):
    """Subclassed in wrapper module so Manim's module_ops discovers it."""
'''
