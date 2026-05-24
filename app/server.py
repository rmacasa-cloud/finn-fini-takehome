"""
Finn HTTP API.

A single POST /chat endpoint for now. In production this sits behind
Firebase Auth — the API gateway validates the Firebase ID token and
passes through the verified user_id, which we use as the session_id and
as the key for pulling user context from Firestore.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.orchestrator import Orchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Finn API", version="0.1.0")

# In dev only — production locks this down to fini's app origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# Singleton orchestrator. The retriever lazy-loads the embedding model once.
orchestrator = Orchestrator()


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)
    user_context: Optional[dict] = None


class ChatResponse(BaseModel):
    reply: str
    sources: list[str]
    safety_verdict: str
    grounded: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        result = orchestrator.respond(
            session_id=req.session_id,
            user_message=req.message,
            user_context=req.user_context,
        )
    except Exception as exc:
        logger.exception("Unhandled error in /chat: %s", exc)
        raise HTTPException(status_code=500, detail="internal error")

    return ChatResponse(
        reply=result.text,
        sources=result.sources,
        safety_verdict=result.safety_verdict,
        grounded=result.grounded,
    )
