"""Recent Claude models answer HTTP 400 when a request sets temperature, so EvalPen
must not send it unless asked. Ollama keeps 0."""

import io
import json
import urllib.error

import pytest

from evalpen.llm import HTTPLLM, LLMError, get_llm, temperature_for


def capture(monkeypatch, reply):
    sent = {}

    def post(self, url, headers, body):
        sent["body"] = body
        return reply

    monkeypatch.setattr(HTTPLLM, "_post", post)
    return sent


ANTHROPIC_REPLY = {"model": "m", "content": [{"type": "text", "text": "ok"}]}
OPENAI_REPLY = {"model": "m", "choices": [{"message": {"content": "ok"}}]}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("EVALPEN_TEMPERATURE", raising=False)
    monkeypatch.setenv("EVALPEN_NO_CACHE", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")


def test_anthropic_request_has_no_temperature(monkeypatch):
    sent = capture(monkeypatch, ANTHROPIC_REPLY)
    assert get_llm("anthropic:claude-x").complete("hi") == "ok"
    assert "temperature" not in sent["body"]


def test_openai_request_has_no_temperature(monkeypatch):
    sent = capture(monkeypatch, OPENAI_REPLY)
    get_llm("openai:gpt-x").complete("hi")
    assert "temperature" not in sent["body"]


def test_ollama_keeps_zero(monkeypatch):
    sent = capture(monkeypatch, OPENAI_REPLY)
    get_llm("ollama:qwen").complete("hi")
    assert sent["body"]["temperature"] == 0


def test_env_override(monkeypatch):
    monkeypatch.setenv("EVALPEN_TEMPERATURE", "0.2")
    assert temperature_for("anthropic") == 0.2
    monkeypatch.setenv("EVALPEN_TEMPERATURE", "default")
    assert temperature_for("ollama") is None
    monkeypatch.setenv("EVALPEN_TEMPERATURE", "warm")
    with pytest.raises(LLMError):
        temperature_for("openai")


def test_a_rejected_temperature_explains_the_fix(monkeypatch):
    def refuse(req, timeout):
        body = b'{"error": {"message": "temperature is not supported for this model"}}'
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    llm = HTTPLLM("anthropic", "claude-x", "k", "http://x", use_cache=False, temperature=0.0)
    with pytest.raises(LLMError, match="EVALPEN_TEMPERATURE"):
        llm.complete("hi")


def test_judge_file_saves_the_temperature_used(tmp_path):
    from evalpen.judge import Judge

    path = tmp_path / "judge.json"
    Judge("r", ["pass", "fail"], HTTPLLM("ollama", "q", None, "http://x", temperature=0.0)).save(path)
    assert json.loads(path.read_text())["temperature"] == 0.0
