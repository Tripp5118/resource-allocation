"""Chat completions with a primary OpenAI-compatible endpoint and a fallback.

Primary: the TAMU AI API (TAMU_API_BASE_URL, TAMU_API_KEY, TAMU_MODEL), used while it
answers. Fallback: OpenAI (OPENAI_API_KEY, OPENAI_MODEL). A call that the primary
refuses for credits, auth, an unknown model, a bad request, or a rate limit that
outlasts the SDK's retries moves calls to the fallback for a cooldown period.
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Optional

import httpx
import openai
from openai import OpenAI

# Any HTTP error (credits, auth, unknown model, 429 or 5xx after the SDK's retries) or a
# connection failure. The credit-exhausted status of the primary is not documented.
SWITCH_ERRORS = (openai.APIStatusError, openai.APIConnectionError)
CONCURRENCY_RETRIES = 8


class FallbackChat:
    def __init__(self, primary: Optional[OpenAI], primary_model: Optional[str],
                 fallback: OpenAI, fallback_model: str, log_path: Optional[str] = None):
        self.primary, self.primary_model = primary, primary_model
        self.fallback, self.fallback_model = fallback, fallback_model
        self.use_fallback = primary is None
        self.retry_at = 0.0
        self.log_path = Path(log_path) if log_path else None
        self.calls = {"primary": 0, "fallback": 0}

    @property
    def provider(self) -> str:
        return "fallback" if self.use_fallback else "primary"

    @property
    def model(self) -> str:
        return self.fallback_model if self.use_fallback else self.primary_model

    def create(self, **kwargs):
        """kwargs as for chat.completions.create, without `model`."""
        t0 = time.monotonic()
        if self.primary is not None and time.monotonic() >= self.retry_at:
            for attempt in range(CONCURRENCY_RETRIES + 1):
                try:
                    # The TAMU API streams unless stream=false is sent explicitly.
                    resp = self.primary.chat.completions.create(model=self.primary_model, stream=False, **kwargs)
                    if isinstance(resp, str):
                        raise openai.APIConnectionError(message="non-JSON reply", request=None)
                    self.calls["primary"] += 1
                    self.use_fallback = False
                    self._record(resp, "primary", self.primary_model, t0)
                    return resp
                except SWITCH_ERRORS as e:
                    # A concurrency 429 is a passing jam on a shared endpoint: wait and retry it.
                    if (isinstance(e, openai.RateLimitError) and "concurrent" in str(e).lower()
                            and attempt < CONCURRENCY_RETRIES):
                        time.sleep(random.uniform(5, 20))
                        continue
                    self._note(f"primary endpoint failed ({type(e).__name__}: {str(e)[:200]}); using fallback for 15 minutes")
                    self.use_fallback = True
                    self.retry_at = time.monotonic() + 900
                    break
        resp = self.fallback.chat.completions.create(model=self.fallback_model, stream=False, **kwargs)
        self.calls["fallback"] += 1
        self._record(resp, "fallback", self.fallback_model, t0)
        return resp

    def _record(self, resp, provider: str, model: str, t0: float):
        if not self.log_path:
            return
        u = getattr(resp, "usage", None)
        with self.log_path.open("a") as f:
            f.write(json.dumps({"time": time.time(), "provider": provider, "model": model,
                                "latency_s": round(time.monotonic() - t0, 2),
                                "prompt_tokens": getattr(u, "prompt_tokens", None),
                                "completion_tokens": getattr(u, "completion_tokens", None)}) + "\n")

    def _note(self, msg: str):
        print(f"[LLM] {msg}")
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps({"time": time.time(), "event": msg}) + "\n")


def from_env(log_path: Optional[str] = None) -> FallbackChat:
    base, key = os.getenv("TAMU_API_BASE_URL"), os.getenv("TAMU_API_KEY")
    # TAMU_TLS_VERIFY=0 for the Manifest router, which has a self-signed certificate.
    http_client = httpx.Client(verify=os.getenv("TAMU_TLS_VERIFY", "1") != "0", timeout=120)
    primary = OpenAI(base_url=base, api_key=key, max_retries=4, http_client=http_client) if base and key else None
    if primary is None:
        print("[LLM] TAMU_API_BASE_URL or TAMU_API_KEY not set; using OpenAI only")
    return FallbackChat(
        primary=primary,
        primary_model=os.getenv("TAMU_MODEL", "protected.gpt-5.5"),
        fallback=OpenAI(max_retries=4),
        fallback_model=os.getenv("OPENAI_MODEL", "gpt-5.5-2026-04-23"),
        log_path=log_path,
    )
