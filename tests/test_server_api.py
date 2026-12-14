"""Unit tests for the FastAPI + LangGraph SSE studio server."""

from __future__ import annotations

import json
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.memory.judge import MemoryRelevanceJudge
from manim_harness.server.app import create_app
from manim_harness.server.manager import JobManager
from manim_harness.server.models import JobRecord
from manim_harness.server.repository import JobRepository


class FakeLLM:
    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        return (
            (
                '[{"title": "Part A", "prompt": "Scene A", "duration_hint_sec": 6}, '
                '{"title": "Part B", "prompt": "Scene B", "duration_hint_sec": 6}]'
            ),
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

    judge = MemoryRelevanceJudge(FakeLLM(), "studio-judge")

    def fake_pipeline(**kwargs):
        assert kwargs["memory_judge"] is judge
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
        (out_dir / "scene.py").write_text(
            "from manim import *\nclass Demo(Scene):\n    pass\n", encoding="utf-8"
        )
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
        memory_judge=judge,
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
    assert health.json()["memory_judge_enabled"] is True
    assert health.json()["memory_judge_model"] == "studio-judge"
    assert health.json()["docker_ok"] is True
    assert health.json()["sandbox_image_ok"] is True

    create_resp = client.post(
        "/api/jobs",
        json={"prompt": "Explain Self-Attention", "num_scenes": 2, "variant": "v0"},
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
    assert job_detail["variant"] == "full"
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
    restored_item = next(j for j in listed if j["job_id"] == job_id)
    assert restored_item["final_video_url"] == f"/api/jobs/{job_id}/video"
    assert restored_item["subtitles_url"] == f"/api/jobs/{job_id}/subtitles.vtt"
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
    resp = c1.post(
        "/api/jobs", json={"prompt": "Explain Attention", "num_scenes": 1, "variant": "v3"}
    )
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


def test_bounded_cache_and_event_buffer_replay_from_sqlite(tmp_path: Path) -> None:
    runner = MagicMock()
    runner.config.image = "test-image"
    vlm = MagicMock()
    vlm.model = "test-model"
    mem = DualChannelMemoryBank(tmp_path / "memory.db")

    def fake_pipeline(**kwargs):
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(
                pool.map(
                    lambda seq: kwargs["on_event"]({"type": "node_update", "seq": seq}),
                    range(6),
                )
            )
        video = kwargs["output_dir"] / "scene.mp4"
        video.write_bytes(b"video")
        return {
            "status": "succeeded",
            "attempt": 1,
            "last_vlm_score": 9,
            "video_path": str(video),
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "last_error": "",
        }

    def fake_concat(paths: list[Path], out: Path) -> Path:
        out.write_bytes(b"video")
        return out

    base = tmp_path / "studio"
    app = create_app(
        output_base=base,
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=mem,
        pipeline_fn=fake_pipeline,
        concat_fn=fake_concat,
        max_cached_jobs=2,
        max_memory_events=3,
    )
    client = TestClient(app)
    ids = []
    for index in range(4):
        job_id = client.post("/api/jobs", json={"prompt": f"Job {index}"}).json()["job_id"]
        ids.append(job_id)
        with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
            assert response.status_code == 200
            assert sum(line.startswith("data: ") for line in response.iter_lines()) >= 7

    manager = app.state.job_manager
    assert len(manager._active) == 0
    assert len(manager._cache) == 2
    assert all(len(rec.events) <= 3 for rec in manager._cache.values())
    assert client.get(f"/api/jobs/{ids[0]}").json()["status"] == "succeeded"
    assert len(manager._cache) == 2
    with client.stream("GET", f"/api/jobs/{ids[0]}/events") as response:
        replayed = [
            json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")
        ]
    assert sorted(ev["seq"] for ev in replayed if "seq" in ev) == list(range(6))
    assert replayed[-1]["type"] == "job_completed"
    listed = client.get("/api/jobs?limit=4").json()["jobs"]
    assert len(listed) == 4
    assert all(item["final_video_url"] for item in listed)

    restarted = create_app(
        output_base=base,
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=mem,
        max_cached_jobs=2,
    )
    assert len(restarted.state.job_manager._cache) == 0
    with TestClient(restarted).stream("GET", f"/api/jobs/{ids[0]}/events") as response:
        assert sum(line.startswith("data: ") for line in response.iter_lines()) >= 7


def test_queue_limit_returns_429(tmp_path: Path) -> None:
    runner = MagicMock()
    runner.config.image = "test-image"
    vlm = MagicMock()
    vlm.model = "test-model"
    started = threading.Event()
    release = threading.Event()

    def slow_pipeline(**kwargs):
        started.set()
        assert release.wait(timeout=10)
        video = kwargs["output_dir"] / "scene.mp4"
        video.write_bytes(b"video")
        return {
            "status": "succeeded",
            "attempt": 1,
            "last_vlm_score": 9,
            "video_path": str(video),
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "last_error": "",
        }

    app = create_app(
        output_base=tmp_path / "queue",
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=DualChannelMemoryBank(tmp_path / "memory.db"),
        pipeline_fn=slow_pipeline,
        max_active_jobs=1,
        max_queued_jobs=1,
    )
    client = TestClient(app)
    try:
        first = client.post("/api/jobs", json={"prompt": "First job"})
        assert first.status_code == 202
        assert started.wait(timeout=5)
        second = client.post("/api/jobs", json={"prompt": "Second job"})
        assert second.status_code == 202
        assert client.post("/api/jobs", json={"prompt": "Third job"}).status_code == 429
        cancelled_id = second.json()["job_id"]
        cancelled = client.post(f"/api/jobs/{cancelled_id}/cancel")
        assert cancelled.json()["status"] == "cancelled"
        third = client.post("/api/jobs", json={"prompt": "Third job"})
        assert third.status_code == 202
        assert client.get(f"/api/jobs/{cancelled_id}").json()["status"] == "cancelled"
        with client.stream("GET", f"/api/jobs/{cancelled_id}/events") as stream:
            cancelled_events = [
                json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")
            ]
        assert [event["type"] for event in cancelled_events] == ["job_cancelled"]
        assert client.post("/api/jobs", json={"prompt": "Fourth job"}).status_code == 429
    finally:
        release.set()
    for response in (first, third):
        with client.stream("GET", f"/api/jobs/{response.json()['job_id']}/events") as stream:
            assert stream.status_code == 200
            list(stream.iter_lines())


def test_legacy_metadata_import_is_lazy(tmp_path: Path) -> None:
    base = tmp_path / "legacy"
    job_dir = base / "job_old123"
    job_dir.mkdir(parents=True)
    (job_dir / "job_meta.json").write_text(
        json.dumps({"job_id": "old123", "prompt": "Old job", "status": "running"}),
        encoding="utf-8",
    )
    runner = MagicMock()
    runner.config.image = "test-image"
    vlm = MagicMock()
    vlm.model = "test-model"
    app = create_app(
        output_base=base,
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=DualChannelMemoryBank(tmp_path / "memory.db"),
    )
    manager = app.state.job_manager
    assert not manager._active and not manager._cache
    assert TestClient(app).get("/api/jobs/old123").json()["status"] == "interrupted"


def test_repository_honors_large_recent_event_limit(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path)
    rec = JobRecord(
        job_id="many",
        prompt="Many events",
        variant="v3",
        num_scenes=1,
        max_concurrency=1,
        max_retries=1,
        model="test",
        output_dir=tmp_path / "job_many",
        status="succeeded",
    )
    repo.save_job(rec)
    for seq in range(500):
        repo.append_event(rec.job_id, {"type": "node_update", "seq": seq})
    loaded = repo.get_job(rec.job_id, recent_events_limit=500)
    assert loaded is not None
    assert len(loaded.events) == 500
    assert loaded.events[0][1]["seq"] == 0
    assert loaded.events[-1][1]["seq"] == 499


def test_live_sse_uses_memory_until_its_cursor_falls_behind(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path)
    manager = JobManager(tmp_path, repository=repo, max_active_jobs=1, max_memory_events=3)
    rec = JobRecord(
        job_id="live",
        prompt="Live events",
        variant="v3",
        num_scenes=1,
        max_concurrency=1,
        max_retries=1,
        model="test",
        output_dir=tmp_path / "job_live",
        status="running",
        events=deque(maxlen=3),
    )
    repo.save_job(rec)
    with manager._lock:
        manager._active[rec.job_id] = rec

    reads = 0
    original_iter = repo.iter_events

    def counted_iter(*args, **kwargs):
        nonlocal reads
        reads += 1
        return original_iter(*args, **kwargs)

    repo.iter_events = counted_iter
    stream = manager.iter_events(rec.job_id)
    manager.publish(rec.job_id, {"type": "node_update", "seq": 1})
    assert json.loads(next(stream)[6:])["seq"] == 1
    manager.publish(rec.job_id, {"type": "node_update", "seq": 2})
    assert json.loads(next(stream)[6:])["seq"] == 2
    assert reads == 1

    for seq in range(3, 7):
        manager.publish(rec.job_id, {"type": "node_update", "seq": seq})
    assert [json.loads(next(stream)[6:])["seq"] for _ in range(4)] == [3, 4, 5, 6]
    assert reads == 2
    stream.close()


def test_cancel_after_dequeue_does_not_restart_job(tmp_path: Path) -> None:
    runner = MagicMock()
    runner.config.image = "test-image"
    vlm = MagicMock()
    vlm.model = "test-model"
    first_running = threading.Event()
    finish_first = threading.Event()
    second_dequeued = threading.Event()
    finish_dequeue = threading.Event()
    second_done = threading.Event()
    pipeline_calls: list[Path] = []

    def pipeline(**kwargs):
        pipeline_calls.append(kwargs["output_dir"])
        if len(pipeline_calls) == 1:
            first_running.set()
            assert finish_first.wait(timeout=5)
        video = kwargs["output_dir"] / "scene.mp4"
        video.write_bytes(b"video")
        return {
            "status": "succeeded",
            "attempt": 1,
            "last_vlm_score": 9,
            "video_path": str(video),
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "last_error": "",
        }

    app = create_app(
        output_base=tmp_path / "race",
        runner=runner,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm,
        memory_bank=DualChannelMemoryBank(tmp_path / "memory.db"),
        pipeline_fn=pipeline,
        max_active_jobs=1,
    )
    client = TestClient(app)
    manager = app.state.job_manager
    try:
        first = client.post("/api/jobs", json={"prompt": "First job"})
        assert first.status_code == 202
        assert first_running.wait(timeout=5)
        second = client.post("/api/jobs", json={"prompt": "Second job"})
        assert second.status_code == 202
        with manager._queue_cond:
            queued_rec, queued_work = manager._queue[0]

            def paused_work():
                second_dequeued.set()
                assert finish_dequeue.wait(timeout=5)
                queued_work()
                second_done.set()

            manager._queue[0] = (queued_rec, paused_work)
        finish_first.set()
        assert second_dequeued.wait(timeout=5)
        cancelled = client.post(f"/api/jobs/{second.json()['job_id']}/cancel")
        assert cancelled.json()["status"] == "cancelled"
        finish_dequeue.set()
        assert second_done.wait(timeout=5)
        assert client.get(f"/api/jobs/{second.json()['job_id']}").json()["status"] == "cancelled"
        assert len(pipeline_calls) == 1
    finally:
        finish_first.set()
        finish_dequeue.set()


def test_create_app_skips_env_judge_when_llm_client_injected(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MEMORY_JUDGE_ENABLED", "true")
    monkeypatch.setenv("MEMORY_JUDGE_MODEL", "env-judge")
    runner = MagicMock()
    runner.config.image = "manim-harness-sandbox:latest"
    runner.is_docker_available.return_value = (True, "Docker v27.0.0")
    runner.image_exists.return_value = True
    mem = DualChannelMemoryBank(tmp_path / "mem.db")

    app_with_fake_llm = create_app(
        output_base=tmp_path / "app1",
        runner=runner,
        llm_client=FakeLLM(),
        memory_bank=mem,
    )
    h1 = TestClient(app_with_fake_llm).get("/api/health").json()
    assert h1["memory_judge_enabled"] is False
    assert h1["memory_judge_model"] is None

    app_default_llm = create_app(
        output_base=tmp_path / "app2",
        runner=runner,
        memory_bank=mem,
    )
    h2 = TestClient(app_default_llm).get("/api/health").json()
    assert h2["memory_judge_enabled"] is True
    assert h2["memory_judge_model"] == "env-judge"
