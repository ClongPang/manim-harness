"""Application settings loaded from environment variables or .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Manim Harness."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_model: str = "deepseek/deepseek-chat"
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

    max_retries: int = 3

    def has_any_api_key(self) -> bool:
        """Return True if at least one LLM provider API key is configured."""
        return bool(
            self.deepseek_api_key.strip()
            or self.openai_api_key.strip()
            or self.gemini_api_key.strip()
        )

    def has_vlm_config(self) -> bool:
        """Return True if VLM visual review API key and model are configured."""
        return bool(self.vlm_api_key.strip() and self.vlm_model.strip())


def load_settings() -> Settings:
    """Instantiate Settings from current environment / .env."""
    return Settings()
