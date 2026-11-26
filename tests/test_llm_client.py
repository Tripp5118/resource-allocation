from types import SimpleNamespace

import httpx
import openai

from resource_allocation.llm_client import FallbackChat


def _err(cls, status):
    resp = httpx.Response(status, request=httpx.Request("POST", "http://x"))
    return cls("boom", response=resp, body=None)


class Stub:
    def __init__(self, fail=None):
        self.fail, self.n = fail, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.n += 1
        if self.fail is not None:
            raise self.fail
        return SimpleNamespace(model=kw["model"])


def test_primary_used_while_it_answers():
    p, f = Stub(), Stub()
    c = FallbackChat(p, "p-model", f, "f-model")
    assert c.create(messages=[]).model == "p-model"
    assert (p.n, f.n, c.provider) == (1, 0, "primary")


def test_credit_or_auth_error_switches_for_good():
    p = Stub(fail=_err(openai.AuthenticationError, 401))
    f = Stub()
    c = FallbackChat(p, "p-model", f, "f-model")
    assert c.create(messages=[]).model == "f-model"
    assert c.create(messages=[]).model == "f-model"
    assert (p.n, f.n, c.provider, c.model) == (1, 2, "fallback", "f-model")


def test_primary_retried_after_cooldown(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("resource_allocation.llm_client.time.monotonic", lambda: clock[0])
    p = Stub(fail=_err(openai.RateLimitError, 429))
    f = Stub()
    c = FallbackChat(p, "p", f, "f")
    assert c.create(messages=[]).model == "f"
    p.fail = None
    assert c.create(messages=[]).model == "f"
    clock[0] += 900
    assert c.create(messages=[]).model == "p"
    assert c.provider == "primary"


def test_rate_limit_after_retries_switches():
    p = Stub(fail=_err(openai.RateLimitError, 429))
    c = FallbackChat(p, "p", Stub(), "f")
    assert c.create(messages=[]).model == "f"


def test_no_primary_means_fallback_only():
    c = FallbackChat(None, None, Stub(), "f")
    assert c.create(messages=[]).model == "f" and c.provider == "fallback"
