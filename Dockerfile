# Two targets from one file:
#   base  small image (stub speech models, TF-IDF retrieval) - used by CI
#   full  real Whisper + Hugging Face TTS + Chroma client + Claude client - used by docker compose
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd --create-home app && mkdir -p /home/app/.cache && chown app:app /home/app/.cache
WORKDIR /code
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app ./app
COPY data ./data
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS full
USER root
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt
USER app
