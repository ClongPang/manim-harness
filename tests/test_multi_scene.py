"""Unit tests for the multi-scene concurrent planner, worker pool, and FFmpeg stitcher."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

from manim_harness.pipeline.multi_scene import plan_scenes, run_multi_scene


class FakePlannerLLM:
    def __init__(self, reply: str, p_toks: int = 80, c_toks: int = 120) -> None:
        self.reply = reply
        self.p_toks = p_toks
        self.c_toks = c_toks
        self.calls = 0

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        self.calls += 1
        return self.reply, self.p_toks, self.c_toks


def test_plan_scenes_single_multi_and_fallback() -> None:
    llm_single = FakePlannerLLM("[]")
    specs1, p1, c1 = plan_scenes("Draw circle", llm_single, "deepseek/deepseek-flash", num_scenes=1)
    assert len(specs1) == 1
    assert specs1[0].prompt == "Draw circle"
    assert (p1, c1) == (0, 0)
    assert llm_single.calls == 0

    llm_multi = FakePlannerLLM(
        """```json
[
  {"title": "Intro Axes", "prompt": "Scene A prompt", "duration_hint_sec": 6},
  {"title": "Projection", "prompt": "Scene B prompt", "duration_hint_sec": 10},
  {"title": "Summary", "prompt": "Scene C prompt", "duration_hint_sec": 7}
]
```"""
    )
    specs3, p3, c3 = plan_scenes("Attention", llm_multi, "deepseek/deepseek-flash", num_scenes=3)
    assert [s.title for s in specs3] == ["Intro Axes", "Projection", "Summary"]
    assert [s.index for s in specs3] == [1, 2, 3]
    assert specs3[1].duration_hint_sec == 10
    assert (p3, c3) == (80, 120)

    llm_bad = FakePlannerLLM("not valid json at all")
    specs_fb, _, _ = plan_scenes("QuickSort", llm_bad, "deepseek/deepseek-flash", num_scenes=2)
    assert len(specs_fb) == 2
    assert "QuickSort" in specs_fb[0].prompt


def test_run_multi_scene_concurrent_and_stitched(tmp_path: Path) -> None:
    llm = FakePlannerLLM(
        """[
  {"title": "Scene One", "prompt": "Prompt 1", "duration_hint_sec": 6},
  {"title": "Scene Two", "prompt": "Prompt 2", "duration_hint_sec": 6},
  {"title": "Scene Three", "prompt": "Prompt 3", "duration_hint_sec": 6}
]"""
    )
    runner = MagicMock()
    runner.config.image = "manim-harness-sandbox:latest"

    events: list[dict] = []
    lock = threading.Lock()
    active_count = 0
    peak_concurrency = 0

    def fake_pipeline(**kwargs):
        nonlocal active_count, peak_concurrency
        with lock:
            active_count += 1
            peak_concurrency = max(peak_concurrency, active_count)
        try:
            out_dir = kwargs["output_dir"]
            on_event = kwargs.get("on_event")
            if on_event:
                on_event({"type": "node_update", "node": "generate", "attempt": 1, "status": "pending"})
            time.sleep(0.05)
            mp4 = out_dir / "GeneratedScene.mp4"
            mp4.write_bytes(b"mp4-" + kwargs["prompt"].encode("utf-8"))
            kf_dir = out_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)
            (kf_dir / "keyframe_1.png").write_bytes(b"png")
            return {
                "status": "succeeded",
                "attempt": 1,
                "last_vlm_score": 8,
                "video_path": str(mp4),
                "total_prompt_tokens": 100,
                "total_completion_tokens": 200,
                "last_error": "",
            }
        finally:
            with lock:
                active_count -= 1

    def fake_concat(paths: list[Path], out: Path) -> Path:
        out.write_bytes(b"|".join(p.read_bytes() for p in paths))
        return out

    result = run_multi_scene(
        job_id="job123",
        prompt="Explain Attention",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        model="deepseek/deepseek-flash",
        num_scenes=3,
        max_concurrency=2,
        variant="v3",
        on_event=lambda ev: events.append(ev),
        pipeline_fn=fake_pipeline,
        concat_fn=fake_concat,
    )

    assert result.status == "succeeded"
    assert [s.index for s in result.scenes] == [1, 2, 3]
    assert peak_concurrency <= 2
    assert peak_concurrency >= 2
    assert result.total_prompt_tokens == 80 + 300
    assert result.total_completion_tokens == 120 + 600
    assert result.final_video_path is not None
    final_bytes = Path(result.final_video_path).read_bytes()
    assert final_bytes == b"mp4-Prompt 1|mp4-Prompt 2|mp4-Prompt 3"

    ev_types = [e["type"] for e in events]
    assert "planning_started" in ev_types
    assert "scenes_planned" in ev_types
    assert "scene_started" in ev_types
    assert "node_update" in ev_types
    assert "scene_completed" in ev_types
    assert "stitching_started" in ev_types


def test_run_pipeline_on_event_streams_node_updates(tmp_path: Path) -> None:
    from manim_harness.agent.graph import run_pipeline
    from manim_harness.sandbox.docker_runner import SandboxResult

    clean_code = """```python
from manim import *

class DemoScene(Scene):
    def construct(self):
        self.play(Create(Circle()))
```"""

    class SingleLLM:
        def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
            return clean_code, 50, 60

    video_file = tmp_path / "DemoScene.mp4"
    video_file.write_bytes(b"mp4")
    runner = MagicMock()
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video_file,
        duration_seconds=1.0,
    )

    streamed: list[dict] = []
    state = run_pipeline(
        prompt="Draw circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=SingleLLM(),
        enable_precheck=True,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        on_event=lambda ev: streamed.append(ev),
    )

    assert state["status"] == "succeeded"
    nodes = [ev["node"] for ev in streamed if ev.get("type") == "node_update"]
    assert "generate" in nodes
    assert "precheck" in nodes
    assert "render" in nodes


def test_concat_videos_returns_none_on_ffmpeg_failure(tmp_path: Path) -> None:
    from unittest.mock import patch

    from manim_harness.pipeline.multi_scene import concat_videos

    c1 = tmp_path / "c1.mp4"
    c2 = tmp_path / "c2.mp4"
    c1.write_bytes(b"clip1")
    c2.write_bytes(b"clip2")
    out = tmp_path / "final.mp4"

    with (
        patch("manim_harness.pipeline.multi_scene.shutil.which", return_value=None),
        patch(
            "manim_harness.pipeline.multi_scene.subprocess.run",
            return_value=MagicMock(returncode=1),
        ),
    ):
        res = concat_videos([c1, c2], out)

    assert res is None
    assert not out.exists()


def test_run_multi_scene_marks_partial_when_stitch_fails(tmp_path: Path) -> None:
    llm = FakePlannerLLM(
        """[
  {"title": "Part 1", "prompt": "Prompt 1", "duration_hint_sec": 6},
  {"title": "Part 2", "prompt": "Prompt 2", "duration_hint_sec": 6}
]"""
    )
    runner = MagicMock()
    runner.config.image = "manim-harness-sandbox:latest"
    events: list[dict] = []

    def fake_pipeline(**kwargs):
        mp4 = kwargs["output_dir"] / "GeneratedScene.mp4"
        mp4.parent.mkdir(parents=True, exist_ok=True)
        mp4.write_bytes(b"mp4")
        return {
            "status": "succeeded",
            "attempt": 1,
            "video_path": str(mp4),
            "total_prompt_tokens": 10,
            "total_completion_tokens": 20,
            "last_error": "",
        }

    result = run_multi_scene(
        job_id="job_stitch_fail",
        prompt="Two parts",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        num_scenes=2,
        on_event=lambda ev: events.append(ev),
        pipeline_fn=fake_pipeline,
        concat_fn=lambda paths, out: None,
    )

    assert result.status == "partial"
    assert result.final_video_path is None
    assert any(e["type"] == "stitching_failed" for e in events)
