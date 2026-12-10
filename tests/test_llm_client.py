"""No network: a fake primary endpoint checks that limits are waited out on the same model and that
other refusals stop the run instead of switching models."""
import types
import httpx
import openai
from resource_allocation import llm_client


def _err(cls, status, msg):
    return cls(msg, response=httpx.Response(status, request=httpx.Request("POST", "http://router")), body=None)


class FakeEndpoint:
    def __init__(self, errors):
        self.errors, self.n = list(errors), 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.n += 1
        if self.errors:
            raise self.errors.pop(0)
        return types.SimpleNamespace(model="terra", usage=None)


def _chat(primary, fallback):
    return llm_client.FallbackChat(primary, "auto", fallback, "other-model")


def test_window_limit_waits_on_same_model(monkeypatch):
    slept = []
    monkeypatch.setattr(llm_client.time, "sleep", slept.append)
    p, f = FakeEndpoint([_err(openai.RateLimitError, 429, "token window exhausted"),
                         _err(openai.InternalServerError, 503, "busy"),
                         _err(openai.RateLimitError, 429, "Too many concurrent requests")]), FakeEndpoint([])
    resp = _chat(p, f).create(messages=[])
    assert resp.model == "terra" and p.n == 4 and f.n == 0
    assert slept[0] == 60 and slept[1] == 120 and 5 <= slept[2] <= 20


def test_other_refusal_raises_without_fallback(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    p, f = FakeEndpoint([_err(openai.AuthenticationError, 401, "bad key")]), FakeEndpoint([])
    try:
        _chat(p, f).create(messages=[])
        assert False, "should have raised"
    except openai.AuthenticationError:
        pass
    assert f.n == 0


def test_gives_up_after_max_wait(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm_client, "MAX_WAIT_S", 100.0)
    p, f = FakeEndpoint([_err(openai.RateLimitError, 429, "window")] * 10), FakeEndpoint([])
    try:
        _chat(p, f).create(messages=[])
        assert False, "should have raised"
    except openai.RateLimitError:
        pass
    assert f.n == 0 and p.n == 3  # waits 60 + 120 > 100, then stops
