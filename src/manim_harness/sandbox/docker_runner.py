"""Isolated Docker sandbox runner for Manim rendering."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from manim_harness.verify.layout_probe import (
    LayoutProbeResult,
    analyze_frame_snapshots,
)

_SCENE_BASE_NAMES = {"Scene", "ThreeDScene", "MovingCameraScene", "ZoomedScene", "VectorScene"}
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class SandboxConfig(BaseModel):
    """Configuration for the Docker execution sandbox."""

    image: str = "manim-harness-sandbox:latest"
    timeout_seconds: int = 60
    memory_limit: str = "2g"
    cpus: str = "2.0"
    pids_limit: int = 128
    quality: str = "ql"
    network_disabled: bool = True
    read_only_rootfs: bool = True
    enable_layout_probe: bool = False


class SandboxResult(BaseModel):
    """Structured result from a sandbox render attempt."""

    success: bool
    exit_code: int
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    error_summary: str = ""
    video_path: Path | None = None
    duration_seconds: float = 0.0
    command: list[str] = Field(default_factory=list)
    layout_probe: LayoutProbeResult | None = None
    timeline_manifest: dict | None = None
    layout_analyze_ms: float = 0.0
    layout_probe_missing: bool = False


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def extract_scene_name(code: str, fallback: str = "GeneratedScene") -> str:
    """Parse Python AST to return the first Manim Scene subclass name."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return fallback

    first_class: str | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if first_class is None:
                first_class = node.name
            for base in node.bases:
                base_id = _base_name(base)
                if base_id in _SCENE_BASE_NAMES or base_id.endswith("Scene"):
                    return node.name

    return first_class or fallback


def extract_error_summary(stderr: str, stdout: str = "", max_chars: int = 2000) -> str:
    """Extract concise traceback/error lines from Manim subprocess output."""
    combined = "\n".join(part for part in (stderr, stdout) if part).strip()
    if not combined:
        return "Unknown execution error (empty output)."

    cleaned = _ANSI_ESCAPE_RE.sub("", combined).replace("\r", "\n")

    tb_idx = cleaned.rfind("Traceback (most recent call last):")
    if tb_idx != -1:
        summary = cleaned[tb_idx:].strip()
    else:
        filtered_lines = [
            line.rstrip()
            for line in cleaned.splitlines()
            if line.strip() and "%|" not in line and not line.strip().startswith("Animation ")
        ]
        summary = "\n".join(filtered_lines[-30:]).strip() or cleaned

    if len(summary) > max_chars:
        return "...[truncated]...\n" + summary[-max_chars:]
    return summary


def _find_rendered_mp4(media_dir: Path, scene_name: str) -> Path | None:
    """Find the final rendered .mp4 file excluding partial movie chunks."""
    if not media_dir.exists():
        return None
    candidates = [
        path
        for path in media_dir.rglob("*.mp4")
        if "partial_movie_files" not in path.parts and path.is_file()
    ]
    if not candidates:
        return None
    for path in candidates:
        if path.stem == scene_name:
            return path
    return max(candidates, key=lambda p: p.stat().st_size)


class DockerSandboxRunner:
    """Runs Manim scene code inside an isolated, network-disabled Docker container."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def is_docker_available(self) -> tuple[bool, str]:
        """Return (available, detail) by querying the Docker daemon."""
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except FileNotFoundError:
            return False, "docker CLI not found in PATH"
        except subprocess.TimeoutExpired:
            return False, "docker info timed out"

        if proc.returncode == 0:
            return True, f"Docker v{proc.stdout.strip()}"
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        return False, detail

    def image_exists(self) -> bool:
        """Return True if the configured sandbox Docker image exists locally."""
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", self.config.image],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def build_docker_command(
        self,
        work_dir: Path,
        scene_name: str,
        container_name: str,
        script_filename: str = "scene.py",
    ) -> list[str]:
        """Construct a hardened `docker run` command for Manim rendering."""
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
        ]
        if self.config.network_disabled:
            cmd.append("--network=none")
        if self.config.read_only_rootfs:
            cmd.extend(
                [
                    "--read-only",
                    "--tmpfs",
                    "/tmp:rw,nosuid,size=256m",
                    "-e",
                    "XDG_CACHE_HOME=/tmp/.cache",
                    "-e",
                    "MPLCONFIGDIR=/tmp/.mpl",
                ]
            )
        cmd.extend(["-v", f"{work_dir.resolve()}:/work:rw"])
        beats_path = work_dir / "narration_beats.json"
        if beats_path.is_file():
            cmd.extend(["-v", f"{beats_path.resolve()}:/work/narration_beats.json:ro"])
        cmd.extend(
            [
                f"--memory={self.config.memory_limit}",
                f"--memory-swap={self.config.memory_limit}",
                f"--cpus={self.config.cpus}",
                f"--pids-limit={self.config.pids_limit}",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true",
                "-w",
                "/work",
                self.config.image,
                "manim",
                f"-{self.config.quality}",
                "--media_dir",
                "/work/media",
                f"/work/{script_filename}",
                scene_name,
            ]
        )
        return cmd

    def _force_remove_container(self, container_name: str) -> None:
        try:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    def _execute_command(
        self,
        cmd: list[str],
        container_name: str,
        cancel_event: threading.Event | None,
        start: float,
    ) -> tuple[subprocess.CompletedProcess[str] | None, SandboxResult | None]:
        """Run docker command, polling for cancellation when `cancel_event` is provided."""
        if cancel_event is None:
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
                return proc, None
            except subprocess.TimeoutExpired as exc:
                self._force_remove_container(container_name)
                duration = round(time.monotonic() - start, 3)
                stdout = exc.stdout if isinstance(exc.stdout, str) else ""
                stderr = exc.stderr if isinstance(exc.stderr, str) else ""
                return None, SandboxResult(
                    success=False,
                    exit_code=-1,
                    timed_out=True,
                    stdout=stdout,
                    stderr=stderr,
                    error_summary=(
                        f"Sandbox execution timed out after {self.config.timeout_seconds}s "
                        f"and container {container_name} was forcefully removed."
                    ),
                    duration_seconds=duration,
                    command=cmd,
                )

        if cancel_event.is_set():
            return None, SandboxResult(
                success=False,
                exit_code=-2,
                timed_out=False,
                error_summary="Sandbox execution cancelled before start.",
                duration_seconds=0.0,
                command=cmd,
            )

        popen_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        while popen_proc.poll() is None:
            if cancel_event.is_set():
                self._force_remove_container(container_name)
                popen_proc.kill()
                stdout, stderr = popen_proc.communicate()
                return None, SandboxResult(
                    success=False,
                    exit_code=-2,
                    timed_out=False,
                    stdout=stdout or "",
                    stderr=stderr or "",
                    error_summary=(
                        f"Sandbox execution cancelled and container {container_name} "
                        "was forcefully removed."
                    ),
                    duration_seconds=round(time.monotonic() - start, 3),
                    command=cmd,
                )
            if time.monotonic() - start >= self.config.timeout_seconds:
                self._force_remove_container(container_name)
                popen_proc.kill()
                stdout, stderr = popen_proc.communicate()
                return None, SandboxResult(
                    success=False,
                    exit_code=-1,
                    timed_out=True,
                    stdout=stdout or "",
                    stderr=stderr or "",
                    error_summary=(
                        f"Sandbox execution timed out after {self.config.timeout_seconds}s "
                        f"and container {container_name} was forcefully removed."
                    ),
                    duration_seconds=round(time.monotonic() - start, 3),
                    command=cmd,
                )
            time.sleep(0.2)

        stdout, stderr = popen_proc.communicate()
        completed = subprocess.CompletedProcess(
            args=cmd,
            returncode=popen_proc.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
        )
        return completed, None

    def run(
        self,
        code: str,
        output_dir: Path,
        scene_name: str | None = None,
        enable_layout_probe: bool | None = None,
        cancel_event: threading.Event | None = None,
        narration_beats: dict | None = None,
    ) -> SandboxResult:
        """Write code to an isolated temp directory and execute it in Docker."""
        resolved_scene = scene_name or extract_scene_name(code)
        probe_enabled = (
            self.config.enable_layout_probe if enable_layout_probe is None else enable_layout_probe
        )
        container_name = f"manim_sb_{uuid.uuid4().hex[:12]}"
        start = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="manim_sb_") as tmp_dir:
            work_path = Path(tmp_dir)
            media_dir = work_path / "media"
            media_dir.mkdir(parents=True, exist_ok=True)
            # Ensure non-root container user (manimuser) can write media outputs.
            try:
                os.chmod(work_path, 0o777)
                os.chmod(media_dir, 0o777)
            except OSError:
                pass

            scene_file = work_path / "scene.py"
            scene_file.write_text(code, encoding="utf-8")

            script_filename = "scene.py"
            if narration_beats is not None:
                import json as _json

                (work_path / "narration_beats.json").write_text(
                    _json.dumps(narration_beats, indent=2),
                    encoding="utf-8",
                )

            if probe_enabled or narration_beats is not None:
                from manim_harness.audio.timeline import build_combined_wrapper_source

                wrapper_file = work_path / "_probe_wrapper.py"
                wrapper_file.write_text(
                    build_combined_wrapper_source(
                        resolved_scene,
                        enable_layout_probe=probe_enabled,
                        enable_narration_timeline=narration_beats is not None,
                    ),
                    encoding="utf-8",
                )
                script_filename = "_probe_wrapper.py"

            cmd = self.build_docker_command(
                work_path,
                resolved_scene,
                container_name,
                script_filename=script_filename,
            )

            proc, early_result = self._execute_command(cmd, container_name, cancel_event, start)
            if early_result is not None:
                return early_result
            assert proc is not None

            duration = round(time.monotonic() - start, 3)
            if proc.returncode != 0:
                return SandboxResult(
                    success=False,
                    exit_code=proc.returncode,
                    timed_out=False,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    error_summary=extract_error_summary(proc.stderr, proc.stdout),
                    duration_seconds=duration,
                    command=cmd,
                )

            rendered = _find_rendered_mp4(media_dir, resolved_scene)
            if rendered is None:
                return SandboxResult(
                    success=False,
                    exit_code=0,
                    timed_out=False,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    error_summary="Manim exited with code 0, but no rendered .mp4 file was found.",
                    duration_seconds=duration,
                    command=cmd,
                )

            output_dir.mkdir(parents=True, exist_ok=True)
            dest_path = output_dir / f"{resolved_scene}.mp4"
            shutil.copy2(rendered, dest_path)

            probe_result: LayoutProbeResult | None = None
            layout_analyze_ms = 0.0
            probe_json = work_path / "layout_probe.json"
            if probe_enabled and probe_json.exists():
                try:
                    import json

                    snapshots = json.loads(probe_json.read_text(encoding="utf-8"))
                    analyze_start = time.perf_counter()
                    probe_result = analyze_frame_snapshots(snapshots)
                    layout_analyze_ms = round((time.perf_counter() - analyze_start) * 1000, 3)
                except Exception:  # noqa: BLE001 - invalid probe output is handled as missing
                    probe_result = None

            timeline_manifest: dict | None = None
            manifest_json = work_path / "timeline_manifest.json"
            if narration_beats is not None and manifest_json.exists():
                try:
                    import json

                    timeline_manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    timeline_manifest = None

            return SandboxResult(
                success=True,
                exit_code=0,
                timed_out=False,
                stdout=proc.stdout,
                stderr=proc.stderr,
                error_summary="",
                video_path=dest_path,
                duration_seconds=duration,
                command=cmd,
                layout_probe=probe_result,
                layout_analyze_ms=layout_analyze_ms,
                layout_probe_missing=probe_enabled and probe_result is None,
                timeline_manifest=timeline_manifest,
            )
