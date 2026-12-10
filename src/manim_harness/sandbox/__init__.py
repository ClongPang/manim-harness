"""Docker-based isolated sandbox for executing generated Manim scenes."""

from manim_harness.sandbox.docker_runner import (
    DockerSandboxRunner,
    SandboxConfig,
    SandboxResult,
    extract_error_summary,
    extract_scene_name,
)

__all__ = [
    "DockerSandboxRunner",
    "SandboxConfig",
    "SandboxResult",
    "extract_error_summary",
    "extract_scene_name",
]
