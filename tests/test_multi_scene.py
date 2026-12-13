"""Unit tests for the multi-scene concurrent planner, worker pool, and FFmpeg stitcher."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from manim_harness.pipeline.multi_scene import (
    concat_videos,
    plan_scenes,
    plan_storyboard,
    probe_video_fps,
    run_multi_scene,
)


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


def test_plan_storyboard_accepts_contract_legacy_array_and_invalid_json() -> None:
    planner = FakePlannerLLM(
        json.dumps(
            {
                "style_guide": {
                    "background_color": "#FFFFFF",
                    "palette": {"primary": "#2563EB", "text": "#111827"},
                    "symbol_glossary": {"input": "x"},
                },
                "scenes": [
                    {"title": "A", "prompt": "Show input"},
                    {"title": "B", "prompt": "Show output"},
                ],
            }
        )
    )
    scenes, guide, _, _ = plan_storyboard("Explain a function", planner, "test", 2)
    assert [s.prompt for s in scenes] == ["Show input", "Show output"]
    assert guide is not None
    assert guide.background_color == "#FFFFFF"
    assert guide.symbol_glossary == {"input": "x"}
    assert guide.palette["secondary"]
    assert guide.transition_rule

    legacy = FakePlannerLLM('[{"prompt":"First"},{"prompt":"Second"}]')
    legacy_scenes, legacy_guide, _, _ = plan_storyboard("Explain", legacy, "test", 2)
    assert [s.prompt for s in legacy_scenes] == ["First", "Second"]
    assert legacy_guide is None

    broken = FakePlannerLLM("invalid JSON")
    fallback_scenes, fallback_guide, _, _ = plan_storyboard("Explain", broken, "test", 2)
    assert len(fallback_scenes) == 2
    assert fallback_guide is None


def test_plan_storyboard_keeps_partial_guide_with_nulls_and_blank_palette() -> None:
    planner = FakePlannerLLM(
        json.dumps(
            {
                "style_guide": {
                    "background_color": "#FFFFFF",
                    "typography": None,
                    "layout_convention": "",
                    "symbol_glossary": None,
                    "palette": {"primary": "", "secondary": " #10B981 ", "text": None},
                },
                "scenes": [{"prompt": "First"}, {"prompt": "Second"}],
            }
        )
    )
    scenes, guide, _, _ = plan_storyboard("Explain", planner, "test", 2)
    assert len(scenes) == 2
    assert guide is not None
    assert guide.background_color == "#FFFFFF"
    assert guide.typography
    assert guide.layout_convention
    assert guide.symbol_glossary == {}
    assert guide.palette["primary"] == "#60A5FA"
    assert guide.palette["secondary"] == "#10B981"
    assert guide.palette["text"] == "#F8FAFC"


def test_multi_scene_propagates_one_style_without_changing_task_prompts(tmp_path: Path) -> None:
    planner = FakePlannerLLM(
        json.dumps(
            {
                "style_guide": {
                    "background_color": "#FFFFFF",
                    "palette": {"primary": "#2563EB", "text": "#111827"},
                    "symbol_glossary": {"gradient": "\\nabla f"},
                },
                "scenes": [
                    {"title": "First", "prompt": "Explain gradient"},
                    {"title": "Second", "prompt": "Show gradient descent"},
                ],
            }
        )
    )
    runner = MagicMock()
    runner.config.image = "sandbox:test"
    received: list[dict] = []
    events: list[dict] = []

    def fake_pipeline(**kwargs):
        received.append(kwargs)
        return {"status": "failed", "attempt": 0, "video_path": None}

    result = run_multi_scene(
        job_id="style-contract",
        prompt="Explain gradients",
        output_dir=tmp_path,
        runner=runner,
        llm_client=planner,
        num_scenes=2,
        max_concurrency=2,
        pipeline_fn=fake_pipeline,
        on_event=events.append,
    )

    assert result.style_guide is not None
    assert (
        json.loads((tmp_path / "style_guide.json").read_text()) == result.style_guide.model_dump()
    )
    assert {call["prompt"] for call in received} == {"Explain gradient", "Show gradient descent"}
    assert len({call["style_context"] for call in received}) == 1
    assert all("#2563EB" in call["style_context"] for call in received)
    assert all("\\nabla f" in call["vlm_rubric"] for call in received)
    assert next(e for e in events if e["type"] == "scenes_planned")["style_guide"] == (
        result.style_guide.model_dump()
    )


def test_multi_scene_without_guide_does_not_leave_style_file(tmp_path: Path) -> None:
    style_path = tmp_path / "style_guide.json"
    style_path.write_text('{"background_color":"#000000"}')
    runner = MagicMock()
    runner.config.image = "sandbox:test"
    result = run_multi_scene(
        job_id="legacy-plan",
        prompt="Explain",
        output_dir=tmp_path,
        runner=runner,
        llm_client=FakePlannerLLM('[{"prompt":"First"},{"prompt":"Second"}]'),
        num_scenes=2,
        pipeline_fn=lambda **kwargs: {"status": "failed", "attempt": 0},
    )
    assert result.style_guide is None
    assert not style_path.exists()


def test_concat_uses_probed_input_fps(tmp_path: Path) -> None:
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    output = tmp_path / "joined.mp4"
    commands: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        if cmd[0] == "ffprobe":
            return MagicMock(
                returncode=0,
                stdout='{"streams":[{"avg_frame_rate":"60/1"}]}',
            )
        output.write_bytes(b"joined")
        return MagicMock(returncode=0)

    with (
        patch("manim_harness.pipeline.multi_scene.shutil.which", return_value="/usr/bin/tool"),
        patch("manim_harness.pipeline.multi_scene.subprocess.run", side_effect=fake_run),
    ):
        assert concat_videos([first, second], output) == output
    ffmpeg_cmd = next(cmd for cmd in commands if cmd[0] == "ffmpeg")
    assert ffmpeg_cmd[ffmpeg_cmd.index("-r") + 1] == "60"


def test_probe_video_fps_falls_back_after_invalid_fraction(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"clip")
    with (
        patch("manim_harness.pipeline.multi_scene.shutil.which", return_value="/usr/bin/ffprobe"),
        patch(
            "manim_harness.pipeline.multi_scene.subprocess.run",
            side_effect=[
                MagicMock(
                    returncode=0,
                    stdout='{"streams":[{"avg_frame_rate":"0/0","r_frame_rate":"30/1"}]}',
                ),
            ],
        ),
    ):
        assert probe_video_fps(video) == 30


def test_probe_video_fps_defaults_when_host_and_container_probe_fail(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"clip")
    with (
        patch("manim_harness.pipeline.multi_scene.shutil.which", return_value=None),
        patch(
            "manim_harness.pipeline.multi_scene.subprocess.run",
            return_value=MagicMock(returncode=1),
        ) as run,
    ):
        assert probe_video_fps(video) == 30
    assert run.call_args.args[0][0:2] == ["docker", "run"]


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
                on_event(
                    {"type": "node_update", "node": "generate", "attempt": 1, "status": "pending"}
                )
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


def test_style_context_reaches_generation_and_repair_without_rewriting_prompt(
    tmp_path: Path,
) -> None:
    from manim_harness.agent.graph import run_pipeline
    from manim_harness.sandbox.docker_runner import SandboxResult

    class RecordingLLM:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def complete(self, messages, model):
            self.messages.append(messages[-1]["content"])
            return "from manim import *\nclass Demo(Scene):\n    def construct(self): pass", 1, 1

    llm = RecordingLLM()
    video = tmp_path / "Demo.mp4"
    video.write_bytes(b"video")
    runner = MagicMock()
    runner.run.side_effect = [
        SandboxResult(success=False, exit_code=1, error_summary="render failed"),
        SandboxResult(success=True, exit_code=0, video_path=video),
    ]
    state = run_pipeline(
        prompt="Explain derivative",
        style_context="Use shared blue for the derivative symbol",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        max_retries=2,
        enable_precheck=False,
        enable_layout_probe=False,
    )
    assert state["status"] == "succeeded"
    assert len(llm.messages) == 2
    assert all("Use shared blue" in message for message in llm.messages)
    assert state["prompt"] == "Explain derivative"


def test_style_rubric_reaches_existing_vlm_review(tmp_path: Path) -> None:
    from manim_harness.agent.graph import run_pipeline
    from manim_harness.sandbox.docker_runner import SandboxResult
    from manim_harness.verify.vlm_reviewer import VLMReviewResult

    class SingleLLM:
        def complete(self, messages, model):
            return "from manim import *\nclass Demo(Scene):\n    def construct(self): pass", 1, 1

    video = tmp_path / "Demo.mp4"
    video.write_bytes(b"video")
    runner = MagicMock()
    runner.run.return_value = SandboxResult(success=True, exit_code=0, video_path=video)
    reviewer = MagicMock()
    reviewer.review.return_value = VLMReviewResult(passed=True, score=8)

    state = run_pipeline(
        prompt="Explain derivative",
        output_dir=tmp_path,
        runner=runner,
        llm_client=SingleLLM(),
        vlm_reviewer=reviewer,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=True,
        vlm_rubric="Shared palette: blue derivative",
    )
    assert state["status"] == "succeeded"
    assert reviewer.review.call_args.kwargs["rubric"] == "Shared palette: blue derivative"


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
