"""Export Manim CE public symbols and core class attributes as JSON."""

from __future__ import annotations

import json
import manim

CORE_CLASSES = [
    "Scene",
    "ThreeDScene",
    "MovingCameraScene",
    "Mobject",
    "VMobject",
    "VGroup",
    "Axes",
    "NumberPlane",
    "Text",
    "MathTex",
    "Tex",
    "Circle",
    "Square",
    "Arrow",
    "Dot",
    "Line",
    "Surface",
    "ValueTracker",
]


def main() -> None:
    exports = sorted(name for name in dir(manim) if not name.startswith("_"))
    class_members: dict[str, list[str]] = {}
    for cls_name in CORE_CLASSES:
        cls = getattr(manim, cls_name, None)
        if cls is not None:
            class_members[cls_name] = sorted(
                attr for attr in dir(cls) if not attr.startswith("_")
            )

    payload = {
        "manim_version": manim.__version__,
        "exports": exports,
        "class_members": class_members,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
