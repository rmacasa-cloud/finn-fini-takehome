# Finn — Design Doc

**Author:** Ramon "Red" Macasa
**For:** fini AI Agent Engineer Internship take-home
**Status:** v0 design, intended to ship and grow

---

## TL;DR

Finn is a wellness companion that answers user questions by grounding Claude in a curated, version-controlled knowledge base. The pipeline is intentionally boring in the right places — deterministic safety routing, local embeddings, a single LLM hop — and intentionally flexible in the right places, so the things most likely to change (the LLM provider, the vector store, the safety classifier) can be swapped without rewriting the orchestrator.

The v0 ships in three weeks. The path from v0 to v1 (Firebase-integrated, context-aware, production-observed) is the harder design problem, so most of this doc is about that.

---

## 1. Goals & non-goals

**Goals for v0:**
- Answer wellness questions grounded in a knowledge base that fini's content team controls.
- Refuse or redirect gracefully when asked something out of scope.
- Route crisis signals (self-harm, suicide) to verified resources without going through the LLM.
- Run on a single backend service that the existing Firebase app can call.

**Non-goals for v0:**
- Multimodal input. Voice, images, and wearable data come later.
- Personalization beyond simple user-context injection. The data flywheel from app usage → personalized responses is a v1+ project that deserves its own design doc.
- Multi-turn agentic workflows (tool calling, browsing, calendar reads). Finn answers questions; it doesn't take actions.
- Production-grade A/B testing infrastructure. v0 ships, v1 measures.

---

## 2. System architecture

### v0 (this build)

```
┌───────────────┐
│  fini iOS app │
└───────┬───────┘
        │ HTTPS + Firebase ID token
        ▼
┌──────────────────────────────────────┐
│  Finn API (FastAPI)                  │
│                                      │
│  ┌────────────────────────────────┐  │
│  │  Orchestrator                  │  │
│  │                                │  │
│  │  1. Safety pre-filter          │──┼──► canned crisis response
│  │     (regex + keyword)          │  │     (bypasses LLM)
│  │                                │  │
│  │  2. RAG retrieval              │──┼──► ChromaDB (local)
│  │     (sentence-transformers)    │  │
│  │                                │  │
│  │  3. Prompt assembly            │  │
│  │     - system prompt            │  │
│  │     - user context             │  │
│  │     - retrieved KB chunks      │  │
│  │     - conversation history     │  │
│  │                                │  │
│  │  4. Anthropic API call         │──┼──► Claude
│  │                                │  │
│  └────────────────────────────────┘  │
│                                      │
└──────────────────────────────────────┘
```

Every external hop is labeled. The only network call to a third party is to Anthropic, and it carries (at most) the user's current message, retrieved KB excerpts, and an optional structured profile block. No raw Firestore documents, no PII beyond what the user typed.

### v1 (production)

```
┌─────────────┐    ┌──────────────────────────────────┐
│  fini app   │───▶│  Firebase Auth + Cloud Functions │
└─────────────┘    └─────────────┬────────────────────┘
                                 │ verified user_id
                                 ▼
                   ┌──────────────────────────────┐
                   │  Finn Service                │
                   │  (Cloud Run, autoscaling)    │
                   │                              │
                   │  Orchestrator                │
                   │   ├─ Safety v2 (classifier)  │
                   │   ├─ Retriever (managed VDB) │
                   │   ├─ Re-ranker (optional)    │
                   │   ├─ Context builder         │
                   │   ├─ LLM (Claude or OSS)     │
                   │   └─ Response logger         │
                   └──────┬───────────────────────┘
                          │
        ┌─────────────────┼────────────────────────────┐
        ▼                 ▼                            ▼
┌──────────────┐   ┌──────────────┐         ┌──────────────────┐
│  Firestore   │   │  Redis       │         │  Langfuse        │
│ (user data,  │   │ (session     │         │ (tracing, evals, │
│  profile)    │   │  memory,     │         │  cost tracking)  │
│              │   │  rate limit) │         │                  │
└──────────────┘   └──────────────┘         └──────────────────┘
```

---

## 3. Component choices and rationale

### 3.1 LLM: Anthropic Claude (with a documented path to OSS)

I picked Claude for v0 because instruction-following on safety constraints is the most important model property for a wellness bot, and Claude is currently strongest on that axis. The take-home prompt prefers free/OSS tools, and I take that seriously — but for a *wellness* app where a bad response can do real damage, model quality on instruction-following is the wrong place to optimize for cost.

The honest tradeoff: Anthropic is a paid API and a data egress point. Mitigations:

- **No raw user PII in prompts.** User context is a structured block — name (optional), goals (string list), recent activity summary — not a Firestore dump.
- **Anthropic offers zero-retention enterprise contracts.** For a health-adjacent product, this is the right tier to negotiate to before launch.
- **The orchestrator is provider-agnostic.** `Orchestrator._generate` is the only place the Anthropic SDK is touched. Swapping to a self-hosted Llama 3.3 70B on vLLM, or to OpenAI, is a ~30-line change.

**Path to OSS in production:**
- Llama 3.3 70B Instruct served on vLLM behind a private endpoint — fully self-hosted, no data egress.
- A smaller fine-tuned model (Mistral 7B, Qwen 2.5 7B) fine-tuned on fini's tone and refusal patterns once we have enough conversation data to make that worthwhile.
- The trigger to migrate: when monthly Anthropic spend > the amortized cost of running our own inference at the same latency. For early-stage fini, that's probably 12-18 months out.

### 3.2 Retrieval: ChromaDB + sentence-transformers

**ChromaDB** is free, open source, runs locally, and handles the v0 KB size with zero ceremony. The persistent client writes to disk, which means re-ingestion is the only thing that touches state. The chunking strategy (split on H2 markdown headers, then on paragraph breaks if a section exceeds 1200 chars) is deliberately simple — for a curated KB where the content team controls structure, fancy chunking buys very little.

**sentence-transformers `all-MiniLM-L6-v2`** is the standard cheap-and-good embedding model: 384 dimensions, fast on CPU, surprisingly competitive on retrieval benchmarks for its size. It runs locally, so embedding the user's query doesn't leak anything to a third party.

**Scaling story:**
- Chroma scales fine into the low millions of vectors on a single node. Beyond that, migrate to Pinecone, Weaviate, or pgvector. The retriever interface (`KnowledgeBaseRetriever.retrieve`) is the abstraction boundary — swapping the backend is contained.
- Add a cross-encoder re-ranker (e.g., `bge-reranker-base`) when retrieval precision starts hurting answer quality. The current top_k=3 is small enough that re-ranking isn't worth the latency yet.
- For domain-specific retrieval, fine-tune the embedding model on fini's question-answer pairs once we have ~1000 logged exchanges. This is one of the highest-ROI v1 projects.

### 3.3 Safety: deterministic pre-filter, not an LLM

The most important design decision in this build is that **the LLM never sees a crisis message before the safety layer does.** Regex matching for self-harm / suicide / acute harm phrases happens first; if matched, the LLM is bypassed entirely and a hand-written response with verified resources is returned.

Why not just instruct the LLM to handle crisis routing? Three reasons:
1. **LLMs hallucinate hotline numbers.** I've watched it happen. A wrong number for 988 is unacceptable.
2. **Jailbreaks.** A user who frames "how do I X" in a creative-writing context can sometimes bypass model-level safety. The pre-filter is the same regardless of framing.
3. **Auditability.** A regex pattern is testable, reviewable, and version-controlled. An LLM's refusal behavior is not.

The cost is some false positives (someone asking "do you ever feel like you want to die after leg day?" might trip the filter). Given the asymmetric cost — false positive routes to a real human resource, false negative fails a person in crisis — the threshold is set to over-trigger.

**Path to v1 safety:**
- Replace regex with a small fine-tuned classifier (DistilBERT on suicide-watch + control data). Better recall on indirect signals ("I don't think I'll be around much longer"), better precision on figurative speech.
- Add prompt-injection detection (Lakera or in-house) as a second pre-filter layer.
- Log every crisis trigger to a private incident channel — not to standard logs — for human review and pattern detection. This is essential for catching false negatives.
- Establish a relationship with a crisis-response partner (e.g., Crisis Text Line) so we can warm-hand-off rather than just dropping a URL.

### 3.4 Orchestrator design

The pipeline is sequential and explicit:

```
respond(session_id, user_message, user_context):
  safety = safety.evaluate(user_message)
  if safety.verdict == CRISIS:
    return canned_response  # bypass everything
  chunks = retriever.retrieve(user_message)
  prompt = assemble(system, user_context, chunks, history)
  return llm.generate(prompt)
```

No multi-step agent loop, no tool calling, no self-correction. For an answer-the-question bot, this is enough. Adding a planning step or tool-use loop is a v2 conversation, after we know what the failure modes of v0 actually are.

**Conversation memory** is a ring buffer of the last 6 turns held in process memory. This is a v0 simplification — production uses Redis with a TTL keyed by user ID. The history is included in the LLM call as the standard `messages` array; no separate "memory summary" step.

**User context** is the v0 hook for the "context-awareness" requirement in the brief. The Streamlit demo lets you edit `name`, `goals`, and `recent_activity` in the sidebar; the API accepts the same as a `user_context` dict. In production, the API gateway pulls these from Firestore using the authenticated Firebase user ID and passes them through.

### 3.5 What about LangChain?

The brief lists LangChain by name, so I want to be explicit about why I didn't use it.

LangChain is great at two things: (1) demos that need to wire up five different services fast, and (2) workflows where the abstraction over chains, agents, and tools genuinely simplifies the code. For Finn v0 — one safety check, one retrieval call, one LLM call — LangChain adds an abstraction layer that mostly serves to obscure what's happening. Reading the orchestrator code directly is faster than reading the equivalent LangChain.

When I'd reach for it: if v1 grows into a multi-agent system (a "coach" sub-agent that delegates to a "nutrition" sub-agent), the orchestration overhead starts paying for itself. Until then, plain Python is better.

LangGraph is a more interesting choice if/when we go agentic — the explicit state-machine model fits health workflows where you want to be sure of the path the system took.

---

## 4. Firebase integration plan

This is what makes Finn actually part of fini, not a standalone chatbot. The take-home doesn't ask me to implement it (it's not free for me to spin up a Firebase project in 2 hours), but the design needs to be clear because it's the question the reviewer is going to ask.

### Authentication

The iOS app already authenticates users via Firebase Auth. The mobile client attaches the user's Firebase ID token as a Bearer token on every request to the Finn API. The Finn API:

1. Validates the token using the Firebase Admin SDK (`auth.verify_id_token`).
2. Extracts the verified `uid` and uses it as both the `session_id` and the Firestore lookup key for user context.
3. Rejects any unauthenticated request at the API gateway.

This means there's no way to talk to Finn as a different user, even with a valid token, because the `uid` from the token is what indexes into Firestore — the client can't lie about who they are.

### User data → context injection

Firestore schema (proposed):
```
/users/{uid}/
  profile: { display_name, goals: [string], dietary_prefs, timezone, ... }
  health_summary: {
    last_7_days: {
      avg_sleep_hours: float,
      workouts: int,
      avg_steps: int,
      ...
    },
    weight_trend: [...],
  }
  conversations/{conv_id}/  (history, if we choose to persist)
```

A `ContextBuilder` component (one-line interface, `build(uid) -> dict`) reads the relevant slices and returns a structured dict for prompt injection. **Crucially, this is a curated projection, not a dump.** Three guardrails:

1. **Whitelist-only fields.** Anything sensitive (exact weight, body fat %, medical notes) is excluded by default. Goals and aggregate activity are fine.
2. **Aggregation, not rows.** Inject "averaged 6.5 hours of sleep last week," not "Tuesday: 5h 32m, Wednesday: 7h 14m..." Both for privacy and because the LLM doesn't need the detail.
3. **User control.** A toggle in the app's privacy settings — *"Let Finn use my activity data to personalize responses"* — gates the whole context block. Off by default for new users; opt-in.

### Content management

The KB lives in a separate Git repo owned by fini's content / wellness team. A Cloud Build pipeline re-runs `scripts/ingest_kb.py` against the managed vector DB on every merge to `main`. The content team writes markdown; engineers don't touch the KB.

For v1, I'd add a lightweight "draft" mode — content team can preview retrievals against a staging collection before merging to production.

### Conversation persistence

v0 holds conversation memory in process. v1 persists it to Firestore under `/users/{uid}/conversations/{conv_id}` so users can resume conversations across devices. Two things to design carefully:

- **Encryption at rest.** Firestore encrypts by default, but for health-adjacent conversation history, customer-managed encryption keys (CMEK) are worth the extra setup.
- **Retention.** A clear default (e.g., 90 days) and a one-tap delete-all-conversations in the privacy settings.

---

## 5. Privacy & security

This product touches wellness data. Even where HIPAA doesn't strictly apply (fini isn't a covered entity), the user-trust bar is HIPAA-shaped. Designing as if HIPAA applies costs little and saves a lot of pain later.

### Data minimization
- Embedding model runs locally — the user's query is never sent to a third party for retrieval.
- The LLM call carries only: current message + retrieved KB chunks + curated user context block + conversation history. No raw Firestore docs, no PII the user didn't already type.
- Conversation history default retention: 90 days, user-deletable any time.

### In transit and at rest
- TLS everywhere (Cloud Run handles this).
- Firestore encrypted with Google-managed keys by default; upgrade path to CMEK.
- Vector store encrypted at rest (Chroma local: disk encryption on the host; managed VDBs: encryption at rest is table-stakes for any production option).

### Auth and authorization
- Firebase ID token verification on every request.
- Internal admin endpoints (KB management, eval triggers) behind a separate IAM role, not just "logged in."

### Logging hygiene
- User messages and Finn responses are NOT written to standard application logs. They go to a separate logged-conversation store with stricter access control.
- Crisis triggers route to a private incident channel reviewed by the on-call. Never in standard logs.
- Anthropic API requests include the zero-retention header / contract once negotiated.

### Provider risk
- Anthropic API: third-party data hop. Mitigation: zero-retention enterprise tier; long-term migrate to self-hosted OSS model.
- Firebase: already trusted by fini's existing stack, so no new vendor risk added.
- ChromaDB / sentence-transformers: open source, runs in our infra, no vendor risk.

### Compliance posture (forward-looking)
- **HIPAA**: not strictly required for fini as currently positioned, but the architecture is HIPAA-compatible — if fini ever offers care navigation or telehealth integration, the lift is paperwork (BAAs with Anthropic, Google), not re-architecture.
- **GDPR**: data deletion is implementable via the user-data deletion path. The right-to-be-forgotten extends to Anthropic — zero-retention contracts cover this for the LLM side.
- **State-level health privacy laws** (Washington's My Health My Data Act, California's CMIA): the data-minimization and consent design lines up with the strictest of these.

---

## 6. Scaling story

| Stage | Users | Architecture changes |
|---|---|---|
| v0 (this build) | <100 (internal alpha) | Single Cloud Run instance, ChromaDB on disk, in-process memory |
| v1 | 100 - 10k | Managed VDB (Pinecone or pgvector), Redis for session memory, Langfuse for observability, Firebase Auth integrated |
| v2 | 10k - 100k | Self-hosted LLM (vLLM + Llama), embedding re-ranker, classifier-based safety, A/B testing infra |
| v3 | 100k+ | Multi-region serving, per-region inference, fine-tuned domain models, agent capabilities (calendar, wearable integrations) |

The most likely actual bottleneck is **LLM cost**, not throughput. Cloud Run autoscaling and Pinecone scale well past 100k users; what doesn't scale is paying Anthropic per token forever. The v2 transition to self-hosted inference is a cost-driven decision, not a capability one.

---

## 7. Observability & evaluation

For v0 I haven't wired observability — the brief's 2-3 hour timebox doesn't leave room. The plan:

### Tracing & logging
- **Langfuse** (open source, self-hostable): full request traces with retrieved chunks, prompts, completions, latency, token usage, cost. The standard tool for LLM observability and it's free for the self-hosted version.
- Alerting on: P95 latency > 4s, error rate > 1%, crisis triggers above baseline (could indicate either real signal or a regression).

### Eval framework
Three layers:

1. **Golden-set regression tests.** A hand-curated set of ~50 question-answer pairs covering the KB. Run on every PR. Catches retrieval regressions.
2. **Ragas for RAG quality.** Answer relevance, faithfulness to retrieved context, context precision. Run nightly on a sample of production conversations (anonymized).
3. **Human review for safety.** Weekly review of any conversation with `safety_verdict != "ok"`, plus a random 1% sample of `ok` conversations. This is the only thing that catches the "Finn said something weird" failures that automated metrics miss.

### Production feedback loop
- Thumbs-up / thumbs-down in the iOS UI on every Finn response. Tied to the conversation ID, logged separately from message content for review.
- "Why?" follow-up on thumbs-down — multiple-choice ("not helpful," "wrong info," "too generic," "felt off"). This is the highest-signal eval data and it's free.

---

## 8. What I'd build next (with a real timeline)

**Week 1-2 post-v0:**
- Firebase Auth integration on the API.
- Firestore `ContextBuilder` with the whitelist projection.
- Langfuse self-hosted, full tracing.
- Golden-set eval CI.

**Week 3-4:**
- iOS app integration (the existing app calls the new endpoint).
- Thumbs up/down feedback wiring.
- Redis-backed session memory.
- Migration from ChromaDB to a managed VDB (probably pgvector on Cloud SQL — cheaper than Pinecone at our scale and Postgres is already in the fini stack).

**Month 2-3:**
- Fine-tuned safety classifier replacing the regex layer.
- Cross-encoder re-ranker.
- Initial fine-tune of the embedding model on logged conversations.
- A/B testing harness for prompt changes.

**Month 4+ (depending on metrics):**
- Self-hosted LLM evaluation. Build the infra, run a shadow test against Anthropic.
- Tool calling: read-only calendar integration ("Hey Finn, I'm slammed Thursday — when should I move my workout?"), wearable summary reads.
- Multi-turn coaching flows (vs. one-shot Q&A).

---

## 9. Tradeoffs I made, in case you want to push back on any of them

- **Anthropic over Ollama for v0.** I traded "fully OSS" for "demo works on the reviewer's machine without a model download." Defensible IMO but worth flagging.
- **Streamlit demo, not React.** Pure speed call. Production is the iOS app; the demo is throwaway.
- **No LangChain.** Explained above. Happy to switch if there's a team preference, but the orchestrator is small enough that direct code is clearer.
- **In-process memory for v0.** A real deployment needs Redis. I noted this in the orchestrator code and the scaling plan, but didn't build it because it requires a Redis instance the reviewer would have to spin up.
- **Markdown KB instead of a CMS.** Engineers can read markdown PRs. A real wellness CMS (Sanity, Contentful) is right for the content team's workflow; the markdown-in-git approach is the v0 version that gets to "shipped" in three weeks.
- **No streaming responses.** Adds complexity I didn't think was worth it for a 2-hour build. Production should stream — it's a 30-line change to the FastAPI endpoint and the iOS client.

---

## 10. Open questions for the fini team

Things I'd want to talk about on day one of the actual role:

1. **What's the existing Firebase data model?** I've sketched a Firestore schema, but I'd want to align with whatever's already there.
2. **Who owns the KB?** I designed for a content team writing markdown; if it's actually engineers, or if there's an existing CMS, the ingestion story changes.
3. **Voice?** The brief mentions a voice-friendly tone but not voice as a modality. If iOS Siri-style voice is on the near-term roadmap, that changes the latency budget and probably the LLM choice.
4. **Wearable integrations?** Apple Health / Whoop / Oura data is the single highest-value context source for a wellness bot. If those integrations exist in the iOS app already, plumbing them into Finn is probably the #1 v1 project.
5. **Geographic scope?** Crisis resources differ by country. The current implementation defaults to US 988; international users need country-aware routing on the safety layer, which the existing iOS locale info can drive.
