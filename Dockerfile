FROM python:3.12-slim AS base
WORKDIR /code
ENV PYTHONUNBUFFERED=1
COPY requirements.txt requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt
# bake Chroma's default embedding model (ONNX MiniLM) into the image
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as D; D()(['warmup'])"
COPY app ./app
COPY data ./data

FROM base AS api
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS bot
CMD ["python", "-m", "app.channels.telegram"]
