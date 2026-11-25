from fastapi import FastAPI

from app.routers import v1

app = FastAPI(title="Voice Support Assistant", version="0.1.0")
app.include_router(v1.router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
