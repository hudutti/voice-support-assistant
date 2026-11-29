from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "stub"  # stub | ollama | anthropic | openai
    stt_provider: str = "stub"  # stub | whisper
    whisper_model: str = "tiny"
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o-mini"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    rag_backend: str = "tfidf"  # tfidf | chroma
    faq_path: str = "data/faq/faq.md"
    rag_top_k: int = 2
    rag_max_distance: float = 1.5  # Chroma only: matches farther than this count as "no answer"
    llm_routing: str = "fallback"  # fallback = LLM only when the FAQ has no answer | always
    telegram_bot_token: str = ""
    chroma_host: str = ""  # empty = in-memory Chroma; set to use a Chroma server
    chroma_port: int = 8000


settings = Settings()
