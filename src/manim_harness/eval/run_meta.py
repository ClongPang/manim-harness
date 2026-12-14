"""Immutable run identity and resume contract."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from manim_harness.eval.models import BenchmarkTask

_NON_CONTRACT_CONFIG_KEYS = frozenset(
    {
        "fresh_memory",
        "save_io",
        "gateway_chat_policy",
        "gateway_vision_policy",
        "gateway_embedding_policy",
        "memory_judge_timeout",
    }
)


def _contract_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k not in _NON_CONTRACT_CONFIG_KEYS}


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
        ).encode()
    ).hexdigest()


class RunMeta(BaseModel):
    run_id: str
    created_at: float = Field(default_factory=time.time)
    git_sha: str = "unknown"
    worktree_diff_hash: str = "clean"
    memory_db_fingerprint: str | None = None
    code_identities: list[str] = Field(default_factory=list)
    resumed_git_shas: list[str] = Field(default_factory=list)
    model: str
    benchmark_name: str | None = None
    task_ids: list[str]
    task_content_hashes: dict[str, str]
    tasks_content_hash: str
    config_snapshot: dict[str, Any]


def git_identity() -> tuple[str, str]:
    def git(*args: str) -> bytes:
        proc = subprocess.run(["git", *args], capture_output=True, check=False)
        return proc.stdout if proc.returncode == 0 else b""

    sha = git("rev-parse", "HEAD").decode().strip() or "unknown"
    tracked = git("diff", "HEAD", "--", "src", "benchmarks", "docker", "pyproject.toml", "uv.lock")
    untracked = git(
        "ls-files", "--others", "--exclude-standard", "--", "src", "benchmarks", "docker"
    )
    digest = hashlib.sha256(tracked)
    for name in sorted(untracked.decode().splitlines()):
        path = Path(name)
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return sha, (digest.hexdigest() if tracked or untracked else "clean")


def memory_fingerprint(db_path: Path | None) -> str | None:
    if db_path is None or not db_path.is_file():
        return None
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM memories ORDER BY id").fetchall()
    return _digest(rows)


def make_run_meta(
    *,
    tasks: list[BenchmarkTask],
    model: str,
    config: dict[str, Any],
    benchmark_name: str | None,
    memory_db: Path | None,
    run_id: str | None = None,
) -> RunMeta:
    sha, diff = git_identity()
    if run_id is None:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")[-32:]
        run_id = f"{stamp}_{slug}_{sha[:7]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", run_id) or run_id in {".", ".."}:
        raise ValueError("Invalid run name")
    task_hashes = {
        t.id: _digest({"id": t.id, "prompt": t.prompt, "rubric": t.format_vlm_rubric()})
        for t in tasks
    }
    return RunMeta(
        run_id=run_id,
        git_sha=sha,
        worktree_diff_hash=diff,
        memory_db_fingerprint=memory_fingerprint(memory_db),
        code_identities=[f"{sha}:{diff}"],
        model=model,
        benchmark_name=benchmark_name,
        task_ids=[t.id for t in tasks],
        task_content_hashes=task_hashes,
        tasks_content_hash=_digest([(t.id, task_hashes[t.id]) for t in tasks]),
        config_snapshot=config,
    )


def prepare_run_dir(
    output_dir: Path, meta: RunMeta, *, resume: bool, allow_code_drift: bool = False
) -> tuple[Path, RunMeta]:
    run_dir = output_dir / meta.run_id
    path = run_dir / "run_meta.json"
    if not resume:
        run_dir.mkdir(parents=True, exist_ok=False)
        path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        return run_dir, meta
    if not path.is_file():
        raise ValueError(f"Cannot resume: {path} does not exist")
    old = RunMeta.model_validate_json(path.read_text(encoding="utf-8"))
    for field in (
        "task_ids",
        "tasks_content_hash",
        "model",
        "memory_db_fingerprint",
    ):
        if getattr(old, field) != getattr(meta, field):
            raise ValueError(f"Cannot resume: {field} changed")
    if _contract_config(old.config_snapshot) != _contract_config(meta.config_snapshot):
        raise ValueError("Cannot resume: config_snapshot changed")
    identity = meta.code_identities[0]
    if identity not in old.code_identities:
        if not allow_code_drift:
            raise ValueError("Cannot resume: code identity changed; pass --allow-code-drift")
        old.code_identities.append(identity)
        if meta.git_sha not in old.resumed_git_shas:
            old.resumed_git_shas.append(meta.git_sha)
        path.write_text(old.model_dump_json(indent=2), encoding="utf-8")
    return run_dir, old
