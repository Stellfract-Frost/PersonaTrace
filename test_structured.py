"""call_structured：签名透传 + 无破坏性。

这里只测两件事：
1. thinking 只在显式给出时才传给 chat_json（老客户端没有这个形参也能跑）；
2. 校验失败时重试会把错误原文带回给模型（既有设计，防回归）。
"""

import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from personatrace.structured import StructuredOutputError, call_structured


class Draft(BaseModel):
    label: str
    confidence: float = 0.5


class StrictClient:
    """只接受 (messages, max_tokens)；收到别的关键字就炸。"""

    def __init__(self, payloads: List[Optional[Dict[str, Any]]]) -> None:
        self.payloads = list(payloads)
        self.calls: List[Dict[str, Any]] = []

    def chat_json(self, messages, max_tokens=1200):
        self.calls.append({"messages": messages, "max_tokens": max_tokens})
        return self.payloads.pop(0) if self.payloads else None


class ThinkingClient(StrictClient):
    def chat_json(self, messages, max_tokens=1200, thinking=None):
        self.calls.append({"messages": messages, "max_tokens": max_tokens, "thinking": thinking})
        return self.payloads.pop(0) if self.payloads else None


def test_thinking_is_not_forwarded_unless_asked():
    """默认不传 thinking：自定义客户端（含测试替身）签名不含它也不会 TypeError。"""
    client = StrictClient([{"label": "想学 Rust"}])
    result = call_structured(client, "extract", Draft)
    assert result.label == "想学 Rust"
    assert "thinking" not in client.calls[0]


def test_thinking_is_forwarded_when_given():
    client = ThinkingClient([{"label": "想学 Rust"}])
    call_structured(client, "extract", Draft, thinking="disabled")
    assert client.calls[0]["thinking"] == "disabled"


def test_retry_carries_the_validation_error():
    """第一次返回非法结构时，第二次的提示里必须带上具体字段错误。"""
    client = StrictClient([{"confidence": 0.9}, {"label": "想学 Rust"}])
    result = call_structured(client, "extract", Draft, retries=1)
    assert result.label == "想学 Rust"
    retry_prompt = client.calls[1]["messages"][-1]["content"]
    assert "label" in retry_prompt            # 指出了缺哪个字段
    assert "invalid" in retry_prompt.lower()


def test_exhausted_retries_raise_structured_error():
    client = StrictClient([None, None, None])
    try:
        call_structured(client, "extract", Draft, retries=1)
    except StructuredOutputError as exc:
        assert exc.attempts == 2
        assert "no parseable JSON" in str(exc.last_error)
    else:  # pragma: no cover - 失败路径必须抛，不能静默回 None
        raise AssertionError("expected StructuredOutputError")


class TimeoutClient(StrictClient):
    def chat_json(self, messages, max_tokens=1200, timeout=None):
        self.calls.append({"timeout": timeout, "max_tokens": max_tokens})
        return self.payloads.pop(0) if self.payloads else None


def test_timeout_is_not_forwarded_unless_asked():
    """默认不传 timeout：老客户端签名不含它也不会 TypeError。"""
    client = StrictClient([{"label": "想学 Rust"}])
    call_structured(client, "extract", Draft)
    assert "timeout" not in client.calls[0]


def test_timeout_is_forwarded_when_given():
    client = TimeoutClient([{"label": "想学 Rust"}])
    call_structured(client, "extract", Draft, timeout=7.5)
    assert client.calls[0]["timeout"] == 7.5


def test_llm_client_passes_the_budget_to_requests(monkeypatch):
    """chat(timeout=) 必须真的落到 requests.post，否则"可配超时"只是装饰。"""
    from personatrace.config import PersonaConfig
    from personatrace.llm_client import DEFAULT_HTTP_TIMEOUT, LLMClient

    seen = {}

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["timeout"] = timeout
        return FakeResp()

    http = SimpleNamespace(post=fake_post, exceptions=SimpleNamespace(RequestException=OSError))
    monkeypatch.setitem(sys.modules, "requests", http)
    client = LLMClient(PersonaConfig(llm_api_key="k"))

    client.chat([{"role": "user", "content": "hi"}])
    assert seen["timeout"] == DEFAULT_HTTP_TIMEOUT   # 不传就保持原样

    client.chat([{"role": "user", "content": "hi"}], timeout=7.5)
    assert seen["timeout"] == 7.5
