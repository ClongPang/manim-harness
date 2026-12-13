"""Unit tests for the Alibaba Bailian VLM visual reviewer."""

from __future__ import annotations

from pathlib import Path

from manim_harness.verify.vlm_reviewer import (
    VLMVisualReviewer,
    build_multimodal_messages,
    parse_vlm_json,
    select_settled_timestamps,
)


class FakeVLMClient:
    def __init__(self, reply: str, p_toks: int = 300, c_toks: int = 80) -> None:
        self.reply = reply
        self.p_toks = p_toks
        self.c_toks = c_toks
        self.calls: list[tuple[str, list[Path]]] = []

    def review_images(
        self, system_prompt: str, user_text: str, image_paths: list[Path]
    ) -> tuple[str, int, int]:
        self.calls.append((user_text, image_paths))
        return self.reply, self.p_toks, self.c_toks


def test_parse_vlm_json_variants() -> None:
    raw = '{"passed": true, "score": 9, "issues": [], "fix_suggestion": ""}'
    assert parse_vlm_json(raw)["score"] == 9

    fenced = 'Here is my review:\n```json\n{"passed": false, "score": 4, "issues": ["blurry"], "fix_suggestion": "enlarge text"}\n```'
    parsed = parse_vlm_json(fenced)
    assert parsed["passed"] is False
    assert parsed["issues"] == ["blurry"]

    malformed = "not json at all"
    fallback = parse_vlm_json(malformed)
    assert fallback["passed"] is False


def test_build_multimodal_messages_base64_png(tmp_path: Path) -> None:
    img = tmp_path / "frame1.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    msgs = build_multimodal_messages("sys", "check this", [img])
    assert msgs[0]["role"] == "system"
    user_parts = msgs[1]["content"]
    assert user_parts[0]["type"] == "image_url"
    assert user_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user_parts[1] == {"type": "text", "text": "check this"}


def test_vlm_reviewer_pass_and_reject(tmp_path: Path) -> None:
    kf1 = tmp_path / "k1.png"
    kf2 = tmp_path / "k2.png"
    kf1.write_bytes(b"png1")
    kf2.write_bytes(b"png2")

    pass_client = FakeVLMClient('{"passed": true, "score": 8, "issues": [], "fix_suggestion": ""}')
    reviewer_ok = VLMVisualReviewer(
        min_score=7,
        client=pass_client,
        keyframe_extractor=lambda vp, od, n: [kf1, kf2],
    )
    res_ok = reviewer_ok.review("Draw circle", tmp_path / "v.mp4", tmp_path)
    assert res_ok.passed is True
    assert res_ok.score == 8
    assert res_ok.skipped is False
    assert res_ok.prompt_tokens == 300

    reject_client = FakeVLMClient(
        '```json\n{"passed": false, "score": 4, "issues": ["Label too small"], "fix_suggestion": "Use font_size=36"}\n```'
    )
    reviewer_bad = VLMVisualReviewer(
        min_score=7,
        client=reject_client,
        keyframe_extractor=lambda vp, od, n: [kf1, kf2],
    )
    res_bad = reviewer_bad.review("Draw circle", tmp_path / "v.mp4", tmp_path)
    assert res_bad.passed is False
    assert res_bad.score == 4
    assert "Label too small" in res_bad.formatted_feedback
    assert "font_size=36" in res_bad.formatted_feedback


def test_vlm_reviewer_skips_when_api_key_missing(tmp_path: Path) -> None:
    reviewer = VLMVisualReviewer(api_key="")
    res = reviewer.review("Draw circle", tmp_path / "missing.mp4", tmp_path)
    assert res.skipped is True
    assert res.passed is True
    assert res.score is None


def test_select_settled_timestamps_avoids_transition_and_blank_frames() -> None:
    frame_size = 64 * 36
    # Empty fallback returns evenly spaced defaults
    assert select_settled_timestamps([], 4.0, 10.0, 3) == [2.5, 5.5, 8.5]

    # 10s @ 4 fps = 40 frames (indices 0..39)
    frames: list[bytes] = []
    for idx in range(40):
        if idx <= 5:
            val = 0  # blank black frames at t=0..1.25s
        elif 6 <= idx <= 11:
            val = 30 + idx * 15  # transition ramp covering t=2.5s (idx=10)
        elif 12 <= idx <= 14:
            val = 200  # settled plateau at t=3.0..3.5s (idx=13 has 0 motion)
        elif 15 <= idx <= 22:
            val = 40 + (idx - 15) * 12  # transition ramp covering t=5.5s (idx=22)
        elif 23 <= idx <= 26:
            val = 180  # settled plateau at t=5.75..6.5s (idx=24,25 have 0 motion)
        elif 27 <= idx <= 35:
            val = 50 + (idx - 27) * 12  # transition ramp covering t=8.5s (idx=34)
        else:
            val = 160  # settled plateau at t=9.0..9.75s (idx=37,38 have 0 motion)
        frames.append(bytes([val]) * frame_size)

    selected = select_settled_timestamps(frames, 4.0, 10.0, 3)
    assert len(selected) == 3
    assert selected[0] == 3.25  # picked static plateau instead of 2.5s transition ramp
    assert selected[1] in (6.0, 6.25)  # picked static plateau instead of 5.5s transition ramp
    assert selected[2] in (9.25, 9.5)  # picked static plateau instead of 8.5s transition ramp

    # Blank static frames should be skipped in favor of non-blank settled frames
    blank_then_content = [
        bytes([0]) * frame_size,
        bytes([0]) * frame_size,
        bytes([120]) * frame_size,
        bytes([120]) * frame_size,
    ]
    picked_non_blank = select_settled_timestamps(blank_then_content, 2.0, 2.0, 1)
    assert picked_non_blank[0] >= 1.0


def test_vlm_reviewer_injects_rubric_into_prompt(tmp_path: Path) -> None:
    kf = tmp_path / "k1.png"
    kf.write_bytes(b"png1")
    client = FakeVLMClient('{"passed": true, "score": 8, "issues": [], "fix_suggestion": ""}')
    reviewer = VLMVisualReviewer(
        min_score=7,
        client=client,
        keyframe_extractor=lambda vp, od, n: [kf],
    )
    reviewer.review("Draw blocks", tmp_path / "v.mp4", tmp_path, rubric="Check collision counter")
    assert "Task-specific evaluation rubric:" in client.calls[0][0]
    assert "Check collision counter" in client.calls[0][0]

    client2 = FakeVLMClient('{"passed": true, "score": 8, "issues": [], "fix_suggestion": ""}')
    reviewer2 = VLMVisualReviewer(
        min_score=7,
        client=client2,
        keyframe_extractor=lambda vp, od, n: [kf],
    )
    reviewer2.review("Draw blocks", tmp_path / "v.mp4", tmp_path)
    assert "rubric" not in client2.calls[0][0]
