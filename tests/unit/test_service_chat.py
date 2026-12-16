"""LLMService.chat 的重试控制流。

这里用「假 client」替换真网络：
把 LLMClient.get_client 换成一个返回 RunnableLambda 的桩，
behavior 内部计数，于是「到底调用了几次」变成可断言的确定值。

为什么不让 ChatOpenAI 自己去重试：
ChatOpenAI 自带 max_retries，若不关掉，调用次数会被叠成两层，
断言 5 次实际可能变成 6 次或更多，测试就失去意义。
这里的桩是 RunnableLambda，本身不带重试，所以次数干净。
"""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableLambda

import tests.support as st
from llm.client import LLMClient
from llm.errors import AuthenticationError, RateLimitError, ResponseParseError
from llm.service import LLMService


@pytest.fixture
def make_service(monkeypatch, llm_cfg):
    """构造一个 client 被替换掉的 LLMService，并返回可读取的调用计数器。"""

    def _make(behavior, *, max_retries: int = 3):
        fake_client = RunnableLambda(behavior)
        # 用 *args/**kwargs 兜住类方法/实例方法两种调用形态，
        # 避免被测代码把 get_client 当 classmethod 还是 instance method 调时踩坑
        monkeypatch.setattr(
            LLMClient, "get_client", staticmethod(lambda *a, **k: fake_client)
        )
        cfg = llm_cfg.model_copy(update={"max_retries": max_retries})
        return LLMService(cfg)

    return _make


@pytest.fixture
def counter():
    return {"n": 0}


def test_chat_returns_model_text(make_service):
    service = make_service(lambda _: "假回答")

    assert service.chat("你好") == "假回答"


def test_chat_calls_client_exactly_once_on_success(make_service, counter):
    def behavior(_):
        counter["n"] += 1
        return "ok"

    make_service(behavior).chat("你好")

    assert counter["n"] == 1


def test_chat_returns_first_successful_reply_after_transient_error(
    make_service, counter
):
    def behavior(_):
        counter["n"] += 1
        if counter["n"] == 1:
            raise st.rate_limit_error()
        return "第二次成功"

    result = make_service(behavior, max_retries=3).chat("你好")

    assert result == "第二次成功"
    assert counter["n"] == 2


def test_chat_raises_parse_error_on_empty_reply(make_service, counter):
    def behavior(_):
        counter["n"] += 1
        return ""

    service = make_service(behavior, max_retries=3)

    with pytest.raises(ResponseParseError):
        service.chat("你好")

    # 空响应属可重试响应异常，应耗尽全部尝试次数
    assert counter["n"] == 3


def test_chat_does_not_retry_authentication_error(make_service, counter):
    def behavior(_):
        counter["n"] += 1
        raise st.auth_error()

    service = make_service(behavior, max_retries=5)

    with pytest.raises(AuthenticationError):
        service.chat("你好")

    # Key 错了重试多少次都一样，必须只调一次
    assert counter["n"] == 1


@pytest.mark.parametrize("max_retries", [1, 2, 4], ids=lambda n: f"max_{n}")
def test_chat_stops_at_max_retries(make_service, counter, max_retries):
    def behavior(_):
        counter["n"] += 1
        raise st.rate_limit_error()

    service = make_service(behavior, max_retries=max_retries)

    with pytest.raises(RateLimitError):
        service.chat("你好")

    # 断言与显式传入的 max_retries 对齐，而不是硬编码 5，
    # 否则一旦默认值调整，这条用例会变成假绿或假红
    assert counter["n"] == max_retries


def test_chat_propagates_unexpected_exception_without_retry(make_service, counter):
    def behavior(_):
        counter["n"] += 1
        raise ValueError("不是 OpenAI 的错")

    service = make_service(behavior, max_retries=5)

    with pytest.raises(ValueError):
        service.chat("你好")

    assert counter["n"] == 1


def test_chat_injects_context_into_prompt(make_service):
    seen = {}

    def behavior(prompt_value):
        seen["text"] = prompt_value.to_string()
        return "ok"

    make_service(behavior).chat("问题", context="知识库片段ABC")

    assert "知识库片段ABC" in seen["text"]


def test_chat_uses_custom_system_prompt(make_service):
    seen = {}

    def behavior(prompt_value):
        seen["text"] = prompt_value.to_string()
        return "ok"

    make_service(behavior).chat("问题", prompt_system="你是一名严谨的法官")

    assert "你是一名严谨的法官" in seen["text"]


def test_chat_sends_user_query_to_model(make_service):
    seen = {}

    def behavior(prompt_value):
        seen["text"] = prompt_value.to_string()
        return "ok"

    make_service(behavior).chat("今天青岛下雨吗")

    assert "今天青岛下雨吗" in seen["text"]
