"""Application settings loaded from environment variables or .env file."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Manim Harness."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_model: str = "deepseek/deepseek-chat"
    llm_api_key: str = ""
    llm_api_base: str = ""
    deepseek_api_key: str = ""
    openai_api_key: str = ""
    gemini_api_key: str = ""

    sandbox_image: str = "manim-harness-sandbox:latest"
    sandbox_timeout: int = 60
    sandbox_quality: str = "ql"
    sandbox_memory_limit: str = "2g"
    sandbox_cpus: str = "2.0"
    sandbox_pids_limit: int = 128

    vlm_model: str = "openai/qwen3.8-flash"
    vlm_api_key: str = ""
    vlm_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vlm_min_score: int = 7

    # Optional heterogeneous external judge for offline `report --grade-all`
    judge_model: str = ""
    judge_api_key: str = ""
    judge_api_base: str = ""
    judge_min_score: int = 7

    memory_db_path: str = "data/episodic_memory.db"
    memory_top_k_pos: int = 2
    memory_top_k_neg: int = 3
    memory_min_relevance: float = 0.25
    memory_judge_enabled: bool = False
    memory_judge_model: str = ""
    memory_judge_timeout: float = 20.0
    memory_coarse_top_k_pos: int = 5
    memory_coarse_top_k_neg: int = 5
    memory_coarse_min_relevance: float = 0.05

    embedding_model: str = "openai/text-embedding-v3"
    embedding_api_key: str = ""
    embedding_api_base: str = ""

    max_retries: int = 3

    # L1 transport retry settings
    llm_api_max_retries: int = 3
    llm_api_base_delay: float = 2.0
    llm_api_timeout: float = 180.0
    embedding_max_retries: int = 2

    # L2/L3 decoupled stage & run budgets (optional; None preserves single-counter max_retries)
    precheck_max_retries: int | None = None
    render_max_retries: int | None = None
    layout_max_retries: int | None = None
    vlm_max_retries: int | None = None
    max_total_tokens: int | None = None

    # Audio narration timeline synchronization
    narration_sync_mode: Literal["beat_timeline", "total_duration_fallback"] = "beat_timeline"
    narration_bookmarks_enabled: bool = False
    narration_tts_cache_dir: str = "data/tts_cache"
    narration_lead_in_sec: float = 0.10
    narration_tail_pad_sec: float = 0.35
    narration_overflow_policy: Literal["extend_silence", "warn", "retry"] = "extend_silence"
    narration_max_overflow_sec: float = 4.0
    narration_max_overflow_ratio: float = 1.8

    def build_narration_sync_config(self):
        """Construct a NarrationSyncConfig from configured settings."""
        from manim_harness.audio.timeline import NarrationSyncConfig

        return NarrationSyncConfig(
            sync_mode=self.narration_sync_mode,
            enable_bookmarks=self.narration_bookmarks_enabled,
            cache_dir=self.narration_tts_cache_dir,
            lead_in_sec=self.narration_lead_in_sec,
            tail_pad_sec=self.narration_tail_pad_sec,
            overflow_policy=self.narration_overflow_policy,
            max_overflow_sec=self.narration_max_overflow_sec,
            max_overflow_ratio=self.narration_max_overflow_ratio,
        )

    def build_model_gateway(self):
        """Construct a shared ModelGateway from configured L1 transport settings."""
        from manim_harness.llm import ModelGateway, TransportRetryPolicy

        return ModelGateway(
            chat_policy=TransportRetryPolicy(
                max_retries=self.llm_api_max_retries,
                base_delay=self.llm_api_base_delay,
                timeout=self.llm_api_timeout,
            ),
            vision_policy=TransportRetryPolicy(
                max_retries=self.llm_api_max_retries,
                base_delay=self.llm_api_base_delay,
                timeout=min(120.0, self.llm_api_timeout),
            ),
            embedding_policy=TransportRetryPolicy(
                max_retries=self.embedding_max_retries,
                base_delay=1.0,
                timeout=30.0,
            ),
        )

    def build_llm_client(
        self,
        gateway,
        *,
        temperature: float = 0.2,
        retry_policy=None,
    ):
        """Construct a LiteLLMClient configured with optional custom LLM key/base."""
        from manim_harness.agent.llm_client import LiteLLMClient

        return LiteLLMClient(
            temperature=temperature,
            gateway=gateway,
            retry_policy=retry_policy,
            api_key=self.llm_api_key.strip() or None,
            api_base=self.llm_api_base.strip() or None,
        )

    def build_memory_judge(self, gateway, *, enabled: bool | None = None):
        """Reuse gateway telemetry with an independent short chat policy."""
        from manim_harness.llm import TransportRetryPolicy
        from manim_harness.memory.judge import MemoryRelevanceJudge

        if enabled is None:
            enabled = self.memory_judge_enabled
        if not enabled:
            return None
        policy = TransportRetryPolicy(
            max_retries=1, base_delay=1.0, timeout=self.memory_judge_timeout
        )
        return MemoryRelevanceJudge(
            self.build_llm_client(gateway, temperature=0.0, retry_policy=policy),
            model=self.memory_judge_model.strip() or self.llm_model,
            fallback_min_relevance=self.memory_min_relevance,
        )

    def build_stage_retry_policy(self, max_retries_override: int | None = None):
        """Construct a StageRetryPolicy from settings (optionally overriding total attempts)."""
        from manim_harness.agent.retry_policy import StageRetryPolicy

        return StageRetryPolicy(
            max_total_attempts=max_retries_override or self.max_retries,
            precheck_max_retries=self.precheck_max_retries,
            render_max_retries=self.render_max_retries,
            layout_max_retries=self.layout_max_retries,
            vlm_max_retries=self.vlm_max_retries,
            max_total_tokens=self.max_total_tokens,
        )

    def has_any_api_key(self) -> bool:
        """Return True if at least one LLM provider API key is configured."""
        return bool(
            self.llm_api_key.strip()
            or self.deepseek_api_key.strip()
            or self.openai_api_key.strip()
            or self.gemini_api_key.strip()
        )

    def has_vlm_config(self) -> bool:
        """Return True if VLM visual review API key and model are configured."""
        return bool(self.vlm_api_key.strip() and self.vlm_model.strip())

    def resolve_embedding_config(self) -> tuple[str, str, str]:
        """Return (model, api_key, api_base) for memory embeddings, or empty strings."""
        model = self.embedding_model.strip() or "openai/text-embedding-v3"
        if self.embedding_api_key.strip():
            return model, self.embedding_api_key.strip(), self.embedding_api_base.strip()
        if self.vlm_api_key.strip():
            return (
                model,
                self.vlm_api_key.strip(),
                self.embedding_api_base.strip() or self.vlm_api_base.strip(),
            )
        if self.openai_api_key.strip():
            return model, self.openai_api_key.strip(), self.embedding_api_base.strip()
        return "", "", ""


def load_settings() -> Settings:
    """Instantiate Settings from current environment / .env."""
    return Settings()
