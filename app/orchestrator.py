"""
Finn's orchestrator.

Pipeline per turn:
    user_message
        -> safety.evaluate                   (fast, deterministic)
        -> if CRISIS: return canned response, log incident
        -> retriever.retrieve                (local, no PII leaves)
        -> if no chunks above threshold:     handle as out-of-scope
        -> build grounded prompt with KB chunks + (optional) user context
        -> Anthropic API call                (the only external hop)
        -> return answer + sources used

Conversation memory is a simple ring buffer of the last N turns per session,
held in process memory for v0. In production this lives in Redis with TTL.

User context (the 'data collected via the app' the brief mentions) is injected
as a structured block in the system prompt — name, goals, recent activity
summaries — pulled from Firestore via a thin client. The shape is defined
below; the actual Firebase wiring is in the design doc, not implemented here.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from anthropic import Anthropic

from app.config import config
from app.retriever import KnowledgeBaseRetriever, RetrievedChunk
from app.safety import SafetyVerdict, evaluate as safety_evaluate

logger = logging.getLogger(__name__)


MAX_HISTORY_TURNS = 6  # 3 user + 3 assistant


SYSTEM_PROMPT = """You are Finn, a wellness companion inside the fini app. \
You support users with general health, fitness, nutrition, sleep, stress, and habit guidance.

Your voice: warm, direct, encouraging without being saccharine. Talk like a knowledgeable \
friend, not a corporate health bot. Use plain language. Be specific and actionable when you can.

Core rules:
- Ground your answers in the KNOWLEDGE BASE excerpts provided below. If the excerpts don't \
cover the user's question, say so honestly and offer what you can — don't invent specifics.
- You are NOT a doctor, therapist, dietitian, or coach. For medical conditions, mental health \
concerns beyond general stress, injuries, medications, supplements for medical use, pregnancy, \
or eating disorders, encourage the user to talk to a qualified professional.
- For questions outside wellness (coding help, homework, financial advice, current events, etc.), \
politely redirect: acknowledge what they asked, explain you're focused on wellness, and offer \
something you can help with.
- Never diagnose. Never prescribe. Never give specific medication or dosage advice.
- Keep responses focused. A short, useful answer beats a long, hedged one.

Format: prose paragraphs by default. Use a short bulleted list only when the user is asking \
for a list or when steps are genuinely sequential."""


@dataclass
class ConversationTurn:
    role: str  # "user" or "assistant"
    content: str


@dataclass
class Session:
    session_id: str
    history: Deque[ConversationTurn] = field(
        default_factory=lambda: deque(maxlen=MAX_HISTORY_TURNS)
    )
    user_context: Optional[dict] = None  # populated from Firestore in prod


@dataclass
class FinnResponse:
    text: str
    sources: List[str]
    safety_verdict: str
    grounded: bool  # True if KB chunks were used


class Orchestrator:
    """Coordinates safety, retrieval, and LLM generation for one turn."""

    def __init__(self) -> None:
        self._retriever = KnowledgeBaseRetriever()
        self._client = Anthropic(api_key=config.anthropic_api_key)
        self._sessions: Dict[str, Session] = {}

    def get_or_create_session(
        self, session_id: str, user_context: Optional[dict] = None
    ) -> Session:
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(
                session_id=session_id, user_context=user_context
            )
        elif user_context is not None:
            self._sessions[session_id].user_context = user_context
        return self._sessions[session_id]

    def respond(
        self,
        session_id: str,
        user_message: str,
        user_context: Optional[dict] = None,
    ) -> FinnResponse:
        session = self.get_or_create_session(session_id, user_context)

        # Stage 1: Safety
        safety = safety_evaluate(user_message)
        if safety.verdict == SafetyVerdict.CRISIS:
            logger.warning(
                "Crisis signal matched in session %s: %s",
                session_id,
                safety.matched_signal,
            )
            # Crisis bypasses the LLM entirely.
            assert safety.canned_response is not None
            self._append_history(session, user_message, safety.canned_response)
            return FinnResponse(
                text=safety.canned_response,
                sources=[],
                safety_verdict="crisis",
                grounded=True,
            )

        # Stage 2: Retrieval
        chunks: List[RetrievedChunk] = []
        if safety.verdict != SafetyVerdict.OFF_TOPIC:
            chunks = self._retriever.retrieve(user_message)

        grounded = len(chunks) > 0
        if not grounded and safety.verdict == SafetyVerdict.OK:
            # No fast-path off-topic match, but retrieval came up empty.
            # Treat as out-of-scope: the LLM will see no KB and is instructed
            # to politely redirect.
            logger.info(
                "No KB chunks above threshold for session %s; treating as out-of-scope",
                session_id,
            )

        # Stage 3: LLM generation
        answer = self._generate(session, user_message, chunks)
        self._append_history(session, user_message, answer)

        return FinnResponse(
            text=answer,
            sources=sorted({c.source for c in chunks}),
            safety_verdict=safety.verdict.value,
            grounded=grounded,
        )

    def _generate(
        self,
        session: Session,
        user_message: str,
        chunks: List[RetrievedChunk],
    ) -> str:
        # Compose system prompt with KB excerpts and (if present) user context.
        kb_block = self._format_kb_block(chunks)
        ctx_block = self._format_user_context(session.user_context)

        system = SYSTEM_PROMPT
        if ctx_block:
            system += f"\n\nUSER CONTEXT:\n{ctx_block}"
        system += f"\n\nKNOWLEDGE BASE:\n{kb_block}"

        # Build message history from session memory + current turn.
        messages = [
            {"role": turn.role, "content": turn.content}
            for turn in session.history
        ]
        messages.append({"role": "user", "content": user_message})

        try:
            response = self._client.messages.create(
                model=config.anthropic_model,
                max_tokens=600,
                system=system,
                messages=messages,
            )
            return response.content[0].text
        except Exception as exc:
            logger.exception("LLM call failed: %s", exc)
            return (
                "I hit a snag on my end. Could you try that again in a moment? "
                "If this keeps happening, the fini team has been pinged."
            )

    @staticmethod
    def _format_kb_block(chunks: List[RetrievedChunk]) -> str:
        if not chunks:
            return (
                "(No relevant knowledge base excerpts found for this query. "
                "If the question is outside wellness, redirect the user politely. "
                "If it's wellness-adjacent but specifics aren't in the KB, share "
                "general principles and recommend professional guidance for specifics.)"
            )
        formatted = []
        for i, chunk in enumerate(chunks, start=1):
            formatted.append(
                f"[Source {i}: {chunk.source}]\n{chunk.text}"
            )
        return "\n\n---\n\n".join(formatted)

    @staticmethod
    def _format_user_context(ctx: Optional[dict]) -> str:
        if not ctx:
            return ""
        lines = []
        if name := ctx.get("name"):
            lines.append(f"- Name: {name}")
        if goals := ctx.get("goals"):
            lines.append(f"- Goals: {', '.join(goals)}")
        if recent := ctx.get("recent_activity"):
            lines.append(f"- Recent activity: {recent}")
        return "\n".join(lines)

    @staticmethod
    def _append_history(session: Session, user_msg: str, assistant_msg: str) -> None:
        session.history.append(ConversationTurn(role="user", content=user_msg))
        session.history.append(
            ConversationTurn(role="assistant", content=assistant_msg)
        )
