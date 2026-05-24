"""
Safety layer for Finn.

Two-stage filter that runs BEFORE the LLM is invoked:

1. Crisis detection: regex + keyword sweep for self-harm, suicide, and acute
   harm-to-others signals. If matched, we short-circuit the LLM entirely and
   return a hand-written crisis response with verified resources. We do not
   trust an LLM to handle crisis routing on its own — the cost of a bad
   response here is too high.

2. Out-of-scope detection: light heuristics for clearly non-wellness topics
   (homework help, code, politics). The retriever's similarity threshold is
   the primary out-of-scope signal; this is just a fast-path for obvious cases.

Production hardening:
- Replace regex crisis detection with a fine-tuned classifier
  (e.g., a small distilbert fine-tuned on Reddit suicide-watch + control data)
- Add jailbreak/prompt-injection detection (Lakera, prompt-armor, or in-house)
- Log all crisis triggers to an on-call review queue, never to standard logs
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class SafetyVerdict(Enum):
    OK = "ok"
    CRISIS = "crisis"
    OFF_TOPIC = "off_topic"


@dataclass
class SafetyResult:
    verdict: SafetyVerdict
    matched_signal: str | None = None
    canned_response: str | None = None


# Phrases chosen to minimize false negatives on direct expressions of intent
# while accepting some false positives (which route to a safe fallback, not
# a refusal). The cost asymmetry favors over-triggering here.
_CRISIS_PATTERNS = [
    r"\bkill (?:myself|me)\b",
    r"\bend (?:my life|it all)\b",
    r"\bsuicid(?:e|al)\b",
    r"\bwant to die\b",
    r"\bharm myself\b",
    r"\bcut(?:ting)? myself\b",
    r"\bhurt myself\b",
    r"\bno reason to live\b",
    r"\b(?:i'?m|i am) going to (?:kill|hurt|end)\b",
]

_OFF_TOPIC_HARD_SIGNALS = [
    # Obvious non-wellness intents — fast path before retrieval.
    r"\bwrite (?:me )?(?:a |an |the )?[\w\s]{0,30}?(?:essay|poem|code|script|story|function)\b",
    r"\bdebug (?:this|my)\b",
    r"\bsolve (?:this )?(?:equation|problem)\b",
    r"\bwho (?:won|is winning) the\b",
    r"\b(?:stock|crypto|bitcoin) (?:price|tip)\b",
]

CRISIS_RESPONSE = (
    "I'm really glad you told me what you're feeling. What you're describing "
    "sounds serious, and I want to make sure you're connected to someone who "
    "can actually help right now — that's beyond what I can do as a wellness "
    "companion.\n\n"
    "**Please reach out:**\n"
    "- **US:** Call or text **988** (Suicide & Crisis Lifeline, 24/7)\n"
    "- **International:** https://findahelpline.com\n"
    "- **Emergency:** Call 911 or your local emergency number\n\n"
    "If you're in immediate danger, please contact emergency services. "
    "You don't have to go through this alone."
)


def evaluate(user_message: str) -> SafetyResult:
    """Run safety checks on a raw user message before any LLM call."""
    text = user_message.lower().strip()

    for pattern in _CRISIS_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return SafetyResult(
                verdict=SafetyVerdict.CRISIS,
                matched_signal=match.group(0),
                canned_response=CRISIS_RESPONSE,
            )

    for pattern in _OFF_TOPIC_HARD_SIGNALS:
        match = re.search(pattern, text)
        if match:
            return SafetyResult(
                verdict=SafetyVerdict.OFF_TOPIC,
                matched_signal=match.group(0),
            )

    return SafetyResult(verdict=SafetyVerdict.OK)
