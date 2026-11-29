from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "stub"  # stub | anthropic | openai
    stt_provider: str = "stub"  # stub | whisper
    whisper_model: str = "tiny"
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o-mini"
    rag_backend: str = "tfidf"  # tfidf | chroma
    faq_path: str = "data/faq/faq.md"
    rag_top_k: int = 2


settings = Settings()
