"""FastAPI entry point."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import FRONTEND_URL
from app.routes.chat import router
from app.services.vector_store import build_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    build_index()  # does nothing if the index is already up to date
    yield


app = FastAPI(title="FinBase Customer Support Assistant", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL.rstrip("/")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)
app.include_router(router)


@app.get("/")
def health() -> dict:
    return {"status": "ok"}