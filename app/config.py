from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    llm_provider: str = "stub"  # stub | anthropic | openai
    stt_provider: str = "stub"  # stub | whisper
    anthropic_api_key: str = ""
    openai_api_key: str = ""


settings = Settings()
