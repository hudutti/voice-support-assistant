from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    llm_provider: str = "stub"  # stub | anthropic | openai
    stt_provider: str = "stub"  # stub | whisper
    tts_provider: str = "stub"  # stub | hf
    rag_backend: str = "tfidf"  # tfidf | chroma
    chroma_path: str = "data/chroma"
    whisper_model: str = "tiny"
    anthropic_model: str = "claude-sonnet-5-5"
    anthropic_api_key: str = ""
    openai_api_key: str = ""


settings = Settings()
