"""Shared visual contract for independently rendered storyboard scenes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

_DEFAULT_PALETTE = {
    "primary": "#60A5FA",
    "secondary": "#34D399",
    "accent": "#FBBF24",
    "text": "#F8FAFC",
}


class SceneStyleGuide(BaseModel):
    """Visual choices fixed before concurrent scene generation."""

    background_color: str = "#0F172A"
    palette: dict[str, str] = Field(default_factory=lambda: dict(_DEFAULT_PALETTE))
    typography: str = "Use a consistent title, body, and formula size hierarchy."
    layout_convention: str = (
        "Keep titles in the top band, main visuals in the center, and annotations below."
    )
    symbol_glossary: dict[str, str] = Field(default_factory=dict)
    transition_rule: str = (
        "Use a brief FadeIn opening and FadeOut clearing at the end of each scene."
    )

    @field_validator("palette", mode="before")
    @classmethod
    def fill_missing_palette_roles(cls, value: Any) -> dict[str, str]:
        """Keep the semantic color roles present for partially specified plans."""
        if not isinstance(value, dict):
            return value
        specified = {
            key: color.strip()
            for key, color in value.items()
            if isinstance(color, str) and color.strip()
        }
        return {**_DEFAULT_PALETTE, **specified}


def format_style_prompt(guide: SceneStyleGuide) -> str:
    """Format the common contract for code generation and repair."""
    palette = ", ".join(f"{role}={color}" for role, color in guide.palette.items())
    symbols = ", ".join(f"{concept}={symbol}" for concept, symbol in guide.symbol_glossary.items())
    return "\n".join(
        (
            "Shared visual style contract for this scene and every other scene:",
            f"- Background: {guide.background_color}",
            f"- Semantic palette: {palette}",
            f"- Typography: {guide.typography}",
            f"- Layout: {guide.layout_convention}",
            f"- Shared symbols: {symbols or '(none specified)'}",
            f"- Opening/closing transition: {guide.transition_rule}",
            "Apply this contract in the Manim code; keep the scene self-contained.",
        )
    )


def format_style_rubric(guide: SceneStyleGuide) -> str:
    """Format the same contract as visual review criteria."""
    return "Review this scene against the shared storyboard style.\n" + format_style_prompt(guide)
