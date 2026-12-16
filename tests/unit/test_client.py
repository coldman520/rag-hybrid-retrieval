"""llm/client.py：ChatOpenAI 单例。

单例的正确性靠两件事保证：
1. 只有第一次调用会构造对象，之后直接复用；
2. 构造参数必须如实来自配置对象，不能张冠李戴。

这里不发起任何网络请求，ChatOpenAI 构造本身是纯本地的。
"""

from __future__ import annotations

import pytest
from langchain_openai import ChatOpenAI

from llm.client import LLMClient


@pytest.fixture(autouse=True)
def reset_singleton(monkeypatch):
    """每个用例都从「尚未构造」开始，避免用例之间通过类属性串味。"""
    monkeypatch.setattr(LLMClient, "_client", None)


def test_returns_chat_openai_instance(llm_cfg):
    assert isinstance(LLMClient.get_client(llm_cfg), ChatOpenAI)


def test_returns_same_instance_on_repeated_calls(llm_cfg):
    first = LLMClient.get_client(llm_cfg)
    second = LLMClient.get_client(llm_cfg)

    # 身份相同用 is，不能用 ==（对象相等不代表是同一个实例）
    assert first is second


def test_caches_instance_on_class_attribute(llm_cfg):
    client = LLMClient.get_client(llm_cfg)

    assert LLMClient._client is client


def test_builds_client_only_once(monkeypatch, llm_cfg):
    calls = {"n": 0}
    original = ChatOpenAI

    def counting_factory(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr("llm.client.ChatOpenAI", counting_factory)

    LLMClient.get_client(llm_cfg)
    LLMClient.get_client(llm_cfg)
    LLMClient.get_client(llm_cfg)

    assert calls["n"] == 1


def test_passes_model_and_temperature_from_config(llm_cfg):
    client = LLMClient.get_client(llm_cfg)

    assert client.model_name == llm_cfg.model
    assert client.temperature == llm_cfg.temperature


def test_second_distinct_config_is_ignored_once_cached(llm_cfg):
    from config.Config import LLMconfig

    first = LLMClient.get_client(llm_cfg)
    other_cfg = LLMconfig(
        deepseek_api_key="sk-test-other",
        model="another-model",
    )

    second = LLMClient.get_client(other_cfg)

    # 当前实现是「进程级单例」：配置只在首次生效。
    # 这条用例把这个设计选择固定下来，将来若要支持多模型需同步改这里。
    assert second is first
    assert second.model_name == llm_cfg.model
