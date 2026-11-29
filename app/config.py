from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    llm_provider: str = "stub"  # stub | ollama (local) | anthropic
    stt_provider: str = "stub"  # stub | whisper
    tts_provider: str = "stub"  # stub | hf
    rag_backend: str = "tfidf"  # tfidf | chroma
    chroma_path: str = "data/chroma"
    chroma_host: str = ""  # set to use a Chroma server (e.g. the compose service "chroma") instead of local files
    chroma_port: int = 8000
    api_url: str = ""  # bot only: when set, the Telegram bot calls this API instead of running the models itself
    telegram_bot_token: str = ""  # from @BotFather; set via the TELEGRAM_BOT_TOKEN environment variable
    telegram_allowed_chats: str = ""  # optional comma-separated chat ids; empty = anyone can talk to the bot
    telegram_voice_replies: bool = True
    whisper_model: str = "tiny"
    anthropic_model: str = "claude-sonnet-5-5"
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    llm_routing: str = "fallback"  # fallback: local FAQ/order tools answer first, the LLM only when they cannot | always
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"


settings = Settings()
