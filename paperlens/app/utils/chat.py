import os
import time
import logging
import threading
import itertools

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter

from paperlens.app.config.models import (
    LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    GROQ_REQUESTS_PER_SECOND, GROQ_MAX_RETRIES,
    GEMINI_REQUESTS_PER_SECOND, GEMINI_MAX_RETRIES, GEMINI_THINKING_BUDGET,
    GROQ_PROVIDER, GEMINI_PROVIDER, SMART_MODEL, TASK_MODELS,
)

logger = logging.getLogger(__name__)
load_dotenv()


def _split_keys(raw):
    return [k.strip() for k in (raw or "").split(",") if k.strip()]


def _load_groq_keys():
    """Groq API key pool. GROQ_API_KEYS is a comma-separated list, ONE key per
    SEPARATE Groq account (limits are enforced per account, so same-account keys
    would share a bucket and buy nothing). Falls back to the single GROQ_API_KEY."""
    keys = _split_keys(os.getenv("GROQ_API_KEYS") or os.getenv("GROQ_API_KEY"))
    if not keys:
        raise RuntimeError(
            "No Groq API key found. Set GROQ_API_KEYS (comma-separated pool) "
            "or GROQ_API_KEY in the environment."
        )
    return keys


def _load_gemini_keys():
    """Gemini API key pool (optional). GEMINI_API_KEYS is comma-separated, ONE key
    per SEPARATE Google account (20 RPD is enforced per key). Falls back to
    GEMINI_API_KEY / GOOGLE_API_KEY. Empty is allowed — only errors if a call
    actually routes to the Gemini provider (see get_chat_llm)."""
    return _split_keys(
        os.getenv("GEMINI_API_KEYS") or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )


def _make_pool(keys, requests_per_second):
    """One InMemoryRateLimiter bucket PER key + a thread-safe round-robin cursor.
    Limits are per-account, so a separate bucket per key makes the aggregate
    ceiling scale with the pool size (N keys -> ~N x the free-tier throughput).
    The QA + fact-check branches run in parallel threads, so the cursor is locked."""
    limiters = {
        key: InMemoryRateLimiter(
            requests_per_second=requests_per_second,
            check_every_n_seconds=0.5,
            max_bucket_size=1,
        )
        for key in keys
    }
    cycle = itertools.cycle(keys) if keys else None
    lock = threading.Lock()

    def next_key():
        if cycle is None:
            return None
        with lock:
            return next(cycle)

    return limiters, next_key


_GROQ_KEYS = _load_groq_keys()
_GROQ_LIMITERS = {
    key: InMemoryRateLimiter(
        requests_per_second=GROQ_REQUESTS_PER_SECOND,
        check_every_n_seconds=0.5,
        max_bucket_size=1,
    )
    for key in _GROQ_KEYS
}
# Keys that returned a fatal auth/restriction error — skipped by the round-robin so
# a single dead account (e.g. organization_restricted) can never fail a whole run.
_GROQ_QUARANTINE = set()
_groq_cursor = itertools.cycle(_GROQ_KEYS)
_groq_lock = threading.Lock()
_groq_validated = False


def _is_fatal_key_error(exc):
    """True for errors that mean THIS key is unusable (not a transient rate limit)."""
    m = str(exc).lower()
    return any(s in m for s in (
        "organization_restricted", "invalid_api_key", "invalid api key",
        "unauthorized", "401", "403"))


def _quarantine_groq(key, reason=""):
    with _groq_lock:
        _GROQ_QUARANTINE.add(key)
    live = len(_GROQ_KEYS) - len(_GROQ_QUARANTINE)
    logger.warning(f"Groq key ...{key[-6:]} quarantined ({reason}); {live}/{len(_GROQ_KEYS)} live")


def _ensure_groq_validated():
    """One-time parallel ping of every Groq key on first use; quarantine the dead
    ones up front so no call ever routes to a restricted/invalid account (which 400s
    and kills the run). Set VALIDATE_GROQ_KEYS=0 to skip (e.g. to save startup calls)."""
    global _groq_validated
    with _groq_lock:
        if _groq_validated:
            return
        _groq_validated = True
    if os.getenv("VALIDATE_GROQ_KEYS", "1").lower() in ("0", "false", "no"):
        return
    import concurrent.futures

    def _ping(k):
        try:
            ChatGroq(model=LLM_MODEL, api_key=k, max_tokens=1,
                     max_retries=0).invoke([HumanMessage(content="hi")])
            return k, None
        except Exception as e:  # noqa: BLE001
            return k, e

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(_GROQ_KEYS))) as ex:
        for k, err in ex.map(_ping, _GROQ_KEYS):
            if err and _is_fatal_key_error(err):
                _quarantine_groq(k, "startup validation")
    live = len(_GROQ_KEYS) - len(_GROQ_QUARANTINE)
    logger.info(f"Groq key validation: {live}/{len(_GROQ_KEYS)} live")
    if live == 0:
        logger.error("All Groq keys are restricted/invalid — Groq calls will fail.")


def _next_groq_key():
    """Round-robin over the pool, skipping quarantined keys."""
    with _groq_lock:
        for _ in range(len(_GROQ_KEYS)):
            key = next(_groq_cursor)
            if key not in _GROQ_QUARANTINE:
                return key
        # Everything quarantined — hand back the next key so the caller surfaces a
        # clear provider error rather than looping.
        return next(_groq_cursor)


_GEMINI_KEYS = _load_gemini_keys()
_GEMINI_LIMITERS, _next_gemini_key = _make_pool(_GEMINI_KEYS, GEMINI_REQUESTS_PER_SECOND)
if _GEMINI_KEYS:
    logger.info(f"Gemini pool: {len(_GEMINI_KEYS)} key(s)")
else:
    logger.info("Gemini pool empty (GEMINI_API_KEYS unset) — Gemini tasks will error if invoked")


def _build_groq(model, temperature, max_tokens, reasoning_effort):
    _ensure_groq_validated()
    key = _next_groq_key()
    kwargs = dict(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=None,
        max_retries=GROQ_MAX_RETRIES,
        rate_limiter=_GROQ_LIMITERS[key],
        api_key=key,
    )
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    return ChatGroq(**kwargs)


def _client_groq_key(client):
    """Best-effort read of the api key a ChatGroq client is bound to (for quarantine)."""
    secret = getattr(client, "groq_api_key", None) or getattr(client, "api_key", None)
    if secret is None:
        return None
    return secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret)


def _build_gemini(model, temperature, max_tokens):
    if not _GEMINI_KEYS:
        raise RuntimeError(
            "A call routed to the Gemini provider but no Gemini key is set. "
            "Set GEMINI_API_KEYS (comma-separated pool) in the environment."
        )
    # Lazy import so Groq-only deployments don't need langchain-google-genai.
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = _next_gemini_key()
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        max_output_tokens=max_tokens,
        max_retries=GEMINI_MAX_RETRIES,
        rate_limiter=_GEMINI_LIMITERS[key],
        google_api_key=key,
        # Disable 2.5 Flash "thinking": we want clean JSON fast, not reasoning tokens.
        thinking_budget=GEMINI_THINKING_BUDGET,
    )


def get_chat_llm(temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS, model=LLM_MODEL,
                 provider=GROQ_PROVIDER, reasoning_effort=None):
    """Build a fresh chat client bound to the next key in the given provider's pool
    (round-robin), sharing that key's dedicated rate limiter + SDK backoff.

    Build a fresh client per call (don't cache one at module scope) so successive
    calls actually spread across the pool instead of pinning one account.

    `reasoning_effort="none"` disables chain-of-thought on Groq reasoning models
    (e.g. qwen3.6) — without it they leak <think> blocks that pollute structured
    output. It's Groq-only; the Gemini branch ignores it (thinking is disabled via
    thinking_budget instead).
    """
    if provider == GEMINI_PROVIDER:
        return _build_gemini(model, temperature, max_tokens)
    return _build_groq(model, temperature, max_tokens, reasoning_effort)


def llm_for(task, temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS):
    """Resolve a task name (see config.models.TASK_MODELS) to a pool-rotated client.
    Groq reasoning models (qwen) automatically get reasoning_effort='none'."""
    provider, model = TASK_MODELS[task]
    reasoning_effort = "none" if (provider == GROQ_PROVIDER and model == SMART_MODEL) else None
    return get_chat_llm(temperature=temperature, max_tokens=max_tokens, model=model,
                        provider=provider, reasoning_effort=reasoning_effort)


def token_counts(response):
    """Provider-agnostic (input_tokens, output_tokens) from an AIMessage.

    Groq exposes both usage_metadata and response_metadata['token_usage'];
    Gemini exposes usage_metadata only (input_tokens/output_tokens). Prefer
    usage_metadata (works for both), fall back to the Groq shape, then to zeros."""
    usage = getattr(response, "usage_metadata", None)
    if usage:
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    meta = getattr(response, "response_metadata", None) or {}
    tu = meta.get("token_usage") or {}
    if tu:
        return int(tu.get("prompt_tokens", 0)), int(tu.get("completion_tokens", 0))
    return 0, 0


def invoke_llm_langchain(
    messages, model=LLM_MODEL, temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS,
    provider=GROQ_PROVIDER,
):
    """Invoke the LLM with the given messages (rate-limited + retried).

    On a fatal per-key error (e.g. organization_restricted) the offending Groq key is
    quarantined and the call retries on a FRESH key from the pool, so one dead account
    can't fail the run. Transient errors just retry on the next round-robin key."""
    attempts = 4 if provider == GROQ_PROVIDER else 2
    response = None
    last_exc = None
    for attempt in range(attempts):
        llm = get_chat_llm(temperature=temperature, max_tokens=max_tokens, model=model,
                           provider=provider)
        try:
            response = llm.invoke(messages)
            last_exc = None
            break
        except Exception as e:  # noqa: BLE001
            last_exc = e
            if provider == GROQ_PROVIDER and _is_fatal_key_error(e):
                bad = _client_groq_key(llm)
                if bad:
                    _quarantine_groq(bad, str(e)[:60])
                continue  # immediately try a different key
            logger.warning(f"LLM invoke failed ({type(e).__name__}: {str(e)[:200]}); retry {attempt+1}/{attempts}")
            time.sleep(3)
    if response is None:
        raise last_exc if last_exc else RuntimeError("LLM invoke failed with no response")

    content = getattr(response, "content", response)
    input_tokens, output_tokens = token_counts(response)

    messages.append(AIMessage(content=content))
    return messages, input_tokens, output_tokens


# sample usage
if __name__ == "__main__":
    messages = [
        HumanMessage(content="Why attention is all you need is such an epic paper?")
    ]
    response, _, _ = invoke_llm_langchain(messages)
    print(response[-1].content)
