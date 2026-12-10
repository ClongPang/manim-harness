"""System prompts and code extraction helpers for the V0 Manim agent."""

from __future__ import annotations

import re

WRITER_SYSTEM_PROMPT = """You are an expert mathematical and algorithmic animator using Manim Community Edition (v0.18+).

Follow these strict rules:
1. Return ONLY valid, runnable Python code (no prose explanations outside comments).
2. Always start with `from manim import *`.
3. Define exactly ONE main `Scene` subclass (e.g. `class GeneratedScene(Scene):`) with a complete `construct(self)` method.
4. Use modern Manim Community Edition APIs ONLY:
   - Use `Create(...)` instead of deprecated `ShowCreation(...)`.
   - Use `Text(...)` / `MathTex(...)` / `Tex(...)` instead of deprecated `TextMobject` / `TexMobject`.
   - Use `ReplacementTransform` or `Transform`, `FadeIn`, `FadeOut`, `Write`.
5. Keep animations concise (roughly 5 to 20 seconds total), self-contained (no external asset files or network calls), and visually clear within the default 14.2 x 8.0 frame.
"""

FIXER_USER_TEMPLATE = """The Manim scene code failed to render in the sandbox. Fix the code while preserving the original animation goal.

Original user request:
{prompt}

Broken code:
```python
{code}
```

Sandbox error output:
```
{error}
```

Return ONLY the complete, corrected Python file starting with `from manim import *`.
"""

_FENCED_CODE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


def extract_python_code(raw_text: str) -> str:
    """Extract Python code cleanly from fenced markdown blocks or raw text."""
    text = raw_text.strip()
    matches = _FENCED_CODE_RE.findall(text)
    if matches:
        # Prefer the longest code block in case the model included short snippets first.
        best = max(matches, key=len)
        return best.strip() + "\n"

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip() + "\n"

    return text + ("\n" if text else "")
