"""Unit tests for the FastAPI + LangGraph SSE studio server."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.server.app import create_app


class FakeLLM:
    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        return (
            '[{"title": "Part A", "prompt": "Scene A", "duration_hint_sec": 6}, '
            '{"title": "Part B", "prompt": "Scene B", "duration_hint_sec": 6}]',
            50,
            60,
        )


def test_server_endpoints_and_sse_streaming(tmp_path: Path) -> None:
    runner = MagicMock()
    runner.is_docker_available.return_value = (True, "Docker ready")
    runner.image_exists.return_value = True
    runner.config.image = "manim-harness-sandbox:latest"

    vlm = MagicMock()
    vlm.model = "openai/qwen3.8-flash"

    mem = DualChannelMemoryBank(tmp_path / "studio_mem.db")

    def fake_pipeline(**kwargs):
        out_dir = kwargs["output_dir"]
        on_event = kwargs.get("on_event")
        if on_event:
            on_event(
                {
                    "type": "node_update",
                    "node": "render",
                    "attempt": 1,
                    "status": "succeeded",
                }
            )
        mp4 = out_dir / "GeneratedScene.mp4"
        mp4.write_bytes(b"fake-mp4-" + kwargs["prompt"].encode("utf-8"))
        (out_dir / "scene.py").write_text("from manim import *\nclass Demo(Scene):\n    pass\n", encoding="utf-8")
        nar_payload = {
            "voice": "en-US-AriaNeural",
            "beats": [
                {
                    "index": 1,
                    "text": f"Narration for {kwargs['prompt']}",
                    "visual_cue": "Create scene",
                    "audio_path": str(out_dir / "beat_01.mp3"),
                    "audio_duration_sec": 2.0,
                    "target_run_time": 1.5,
                    "target_wait_time": 0.9,
                    "total_sec": 2.4,
                }
            ],
            "audio_path": None,
            "total_duration_sec": 2.4,
        }
        (out_dir / "narration.json").write_text(json.dumps(nar_payload), encoding="utf-8")
        kf_dir = out_dir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        (kf_dir / "keyframe_1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        return {
            "status": "succeeded",
            "attempt": 1,
            "last_vlm_score": 9,
            "video_path": str(mp4),
            "total_prompt_tokens": 100,
            "total_completion_tokens": 150,
            "last_error": "",
        }

    def fake_concat(paths: list[Path], out: Path) -> Path:
        out.write_bytes(b"".join(p.read_bytes() for p in paths))
        return out

    app = create_app(
        output_base=tmp_path / "studio",
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=mem,
        pipeline_fn=fake_pipeline,
        concat_fn=fake_concat,
        default_model="deepseek/deepseek-flash",
    )
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "manim-harness" in home.text

    icon = client.get("/favicon.ico")
    assert icon.status_code == 200
    assert "image/svg+xml" in icon.headers["content-type"]

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["docker_ok"] is True
    assert health.json()["sandbox_image_ok"] is True

    create_resp = client.post(
        "/api/jobs",
        json={"prompt": "Explain Self-Attention", "num_scenes": 2, "variant": "v3"},
    )
    assert create_resp.status_code == 202
    job_id = create_resp.json()["job_id"]

    streamed_events: list[dict] = []
    with client.stream("GET", f"/api/jobs/{job_id}/events") as sse_resp:
        assert sse_resp.status_code == 200
        for line in sse_resp.iter_lines():
            if line.startswith("data: "):
                streamed_events.append(json.loads(line[6:]))

    ev_types = [e["type"] for e in streamed_events]
    assert "scenes_planned" in ev_types
    assert "node_update" in ev_types
    assert "job_completed" in ev_types

    job_detail = client.get(f"/api/jobs/{job_id}").json()
    assert job_detail["status"] == "succeeded"
    assert job_detail["final_video_url"] == f"/api/jobs/{job_id}/video"
    assert len(job_detail["scenes"]) == 2

    final_video = client.get(f"/api/jobs/{job_id}/video")
    assert final_video.status_code == 200
    assert final_video.headers["content-type"].startswith("video/mp4")
    assert b"Scene A" in final_video.content and b"Scene B" in final_video.content

    scene_video = client.get(f"/api/jobs/{job_id}/scenes/1/video")
    assert scene_video.status_code == 200

    kf_resp = client.get(f"/api/jobs/{job_id}/scenes/1/keyframes/keyframe_1.png")
    assert kf_resp.status_code == 200

    bad_kf = client.get(f"/api/jobs/{job_id}/scenes/1/keyframes/not_png.txt")
    assert bad_kf.status_code == 400

    # Code, narration timeline & WebVTT subtitles inspection
    code_resp = client.get(f"/api/jobs/{job_id}/scenes/1/code")
    assert code_resp.status_code == 200
    assert "from manim import *" in code_resp.json()["code"]

    nar_resp = client.get(f"/api/jobs/{job_id}/narration")
    assert nar_resp.status_code == 200
    assert len(nar_resp.json()["scenes"]) == 2

    vtt_resp = client.get(f"/api/jobs/{job_id}/subtitles.vtt")
    assert vtt_resp.status_code == 200
    assert vtt_resp.text.startswith("WEBVTT")
    assert "Narration for Scene A" in vtt_resp.text
    assert "Narration for Scene B" in vtt_resp.text

    # Cancel endpoint on finished job returns current terminal status
    cancel_resp = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "succeeded"

    # Restart simulation: a new create_app against same output_base restores persisted jobs
    app_restarted = create_app(
        output_base=tmp_path / "studio",
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=mem,
        default_model="deepseek/deepseek-flash",
    )
    client2 = TestClient(app_restarted)
    listed = client2.get("/api/jobs").json()["jobs"]
    assert any(j["job_id"] == job_id and j["status"] == "succeeded" for j in listed)
    assert client2.get(f"/api/jobs/{job_id}/subtitles.vtt").status_code == 200


def test_server_sqlite_persistence_restart_replay_and_retry(tmp_path: Path) -> None:
    import sqlite3

    runner = MagicMock()
    runner.is_docker_available.return_value = (True, "Docker ready")
    runner.image_exists.return_value = True
    runner.config.image = "manim-harness-sandbox:latest"

    vlm = MagicMock()
    vlm.model = "openai/qwen3.8-flash"
    mem = DualChannelMemoryBank(tmp_path / "mem.db")

    def fake_pipeline(**kwargs):
        out_dir = kwargs["output_dir"]
        on_event = kwargs.get("on_event")
        if on_event:
            on_event({"type": "node_update", "node": "render", "attempt": 1, "status": "succeeded"})
        mp4 = out_dir / "GeneratedScene.mp4"
        mp4.write_bytes(b"mp4-" + kwargs["prompt"].encode("utf-8"))
        return {
            "status": "succeeded",
            "attempt": 1,
            "last_vlm_score": 9,
            "video_path": str(mp4),
            "total_prompt_tokens": 20,
            "total_completion_tokens": 30,
            "last_error": "",
        }

    def fake_concat(paths: list[Path], out: Path) -> Path:
        out.write_bytes(b"".join(p.read_bytes() for p in paths))
        return out

    output_base = tmp_path / "studio_sql"
    app1 = create_app(
        output_base=output_base,
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=mem,
        pipeline_fn=fake_pipeline,
        concat_fn=fake_concat,
        default_model="deepseek/deepseek-flash",
    )
    c1 = TestClient(app1)
    resp = c1.post("/api/jobs", json={"prompt": "Explain Attention", "num_scenes": 1, "variant": "v3"})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    with c1.stream("GET", f"/api/jobs/{job_id}/events") as sse1:
        list(sse1.iter_lines())

    assert (output_base / "jobs.db").is_file()

    # Simulate restart: events are replayed from SQLite job_events
    app2 = create_app(
        output_base=output_base,
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=mem,
        pipeline_fn=fake_pipeline,
        concat_fn=fake_concat,
        default_model="deepseek/deepseek-flash",
    )
    c2 = TestClient(app2)
    replayed = []
    with c2.stream("GET", f"/api/jobs/{job_id}/events") as sse2:
        for line in sse2.iter_lines():
            if line.startswith("data: "):
                replayed.append(json.loads(line[6:]))
    replayed_types = [e["type"] for e in replayed]
    assert "node_update" in replayed_types
    assert "job_completed" in replayed_types

    # Simulate an interrupted running job and retry it via POST /api/jobs/{id}/retry
    with sqlite3.connect(output_base / "jobs.db") as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, prompt, variant, num_scenes, max_concurrency, max_retries,
                model, output_dir, status, created_at, updated_at, planned_scenes_json, result_json, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', NULL, '')
            """,
            (
                "stale123",
                "Interrupted task",
                "v3",
                1,
                1,
                2,
                "deepseek/deepseek-flash",
                str(output_base / "job_stale123"),
                "running",
                100.0,
                100.0,
            ),
        )

    app3 = create_app(
        output_base=output_base,
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=mem,
        pipeline_fn=fake_pipeline,
        concat_fn=fake_concat,
        default_model="deepseek/deepseek-flash",
    )
    c3 = TestClient(app3)
    assert c3.get("/api/jobs/stale123").json()["status"] == "interrupted"

    retry_resp = c3.post("/api/jobs/stale123/retry")
    assert retry_resp.status_code == 202
    retry_data = retry_resp.json()
    assert retry_data["retried_from"] == "stale123"
    new_id = retry_data["job_id"]
    with c3.stream("GET", f"/api/jobs/{new_id}/events") as sse3:
        list(sse3.iter_lines())
    assert c3.get(f"/api/jobs/{new_id}").json()["status"] == "succeeded"
