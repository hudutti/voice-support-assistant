import os

# Tests must not depend on a developer's local .env (env vars override .env in pydantic-settings).
for k, v in {"RAG_BACKEND": "tfidf", "LLM_PROVIDER": "stub", "STT_PROVIDER": "stub", "TELEGRAM_BOT_TOKEN": ""}.items():
    os.environ[k] = v
