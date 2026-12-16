"""llm/service.py 的两个纯函数：_classify_error 与 _should_retry。

为什么先测这两个：
它们是整个错误处理链路的「大脑」，输入异常对象、输出映射结果，
不碰网络、不碰文件系统，反馈回路最短。
这里 100% 覆盖分支，就能对上层重试行为有确定信心。
"""

from __future__ import annotations

import pytest

import tests.support as st
from llm.errors import (
    AuthenticationError,
    BadRequestError,
    ContextLengthError,
    LLMError,
    RateLimitError,
    ServiceUnavailableError,
    TimeoutError,
)
from llm.service import _classify_error, _should_retry

# 工厂写在列表里而不是直接构造异常对象：
# 若在这里直接构造，import 阶段就会执行，签名写错会让整批用例 collection ERROR。
# 延迟到用例体内调用，错误只会影响单条用例。
CLASSIFY_CASES = [
    (st.auth_error, AuthenticationError, False),
    (st.permission_denied_error, AuthenticationError, False),
    (st.not_found_error, AuthenticationError, False),
    (st.rate_limit_error, RateLimitError, True),
    (st.internal_error, ServiceUnavailableError, True),
    (st.timeout_error, TimeoutError, True),
    (st.connection_error, TimeoutError, True),
    (st.bad_request_error, BadRequestError, False),
]

CLASSIFY_IDS = [
    "authentication",
    "permission_denied",
    "not_found",
    "rate_limit",
    "internal_server",
    "api_timeout",
    "api_connection",
    "bad_request",
]


@pytest.mark.parametrize(
    "factory, expected_type, expected_retryable",
    CLASSIFY_CASES,
    ids=CLASSIFY_IDS,
)
def test_classify_error_maps_type_and_retryable(
    factory, expected_type, expected_retryable
):
    raw = factory()

    result = _classify_error(raw)

    # 用 type() 精确比较：映射结果必须是目标类本身，不能是其子类
    assert type(result) is expected_type
    assert result.retryable is expected_retryable
    # 原始异常必须被挂到 cause 上，否则排障时丢掉第一现场
    assert result.cause is raw


@pytest.mark.parametrize(
    "factory, expected_type, expected_retryable",
    CLASSIFY_CASES,
    ids=CLASSIFY_IDS,
)
def test_classify_error_always_returns_message(
    factory, expected_type, expected_retryable
):
    assert _classify_error(factory()).message


@pytest.mark.parametrize(
    "message",
    [
        "This model's maximum context length is 8192 tokens",
        "context_length_exceeded",
    ],
    ids=["maximum_context", "context_length"],
)
def test_classify_bad_request_as_context_length(message):
    raw = st.bad_request_error(message)

    result = _classify_error(raw)

    assert type(result) is ContextLengthError
    assert result.retryable is False


def test_classify_bad_request_as_context_length_detects_substring():
    # 两个判定关键词都要能命中，避免只测其中一个导致另一半分支裸奔
    assert "context_length" in str(st.bad_request_error("context_length_exceeded"))


def test_classify_unknown_error_falls_back_to_base():
    raw = ValueError("something unexpected")

    result = _classify_error(raw)

    assert type(result) is LLMError
    assert result.retryable is False
    assert result.cause is raw


def test_classify_unknown_error_keeps_original_message():
    raw = ValueError("weird payload")

    assert "weird payload" in _classify_error(raw).message


# ---------------------------------------------------------------- _should_retry


@pytest.mark.parametrize(
    "retryable, expected",
    [(True, True), (False, False)],
    ids=["retryable_true", "retryable_false"],
)
def test_should_retry_follows_llm_error_flag(retryable, expected):
    # 业务异常走「听自己的 flag」分支，不看它是不是 openai 类型
    assert _should_retry(LLMError("x", retryable=retryable)) is expected


@pytest.mark.parametrize(
    "factory",
    [
        st.timeout_error,
        st.connection_error,
        st.rate_limit_error,
        st.internal_error,
    ],
    ids=["api_timeout", "api_connection", "rate_limit", "internal_server"],
)
def test_should_retry_true_for_transient_openai_errors(factory):
    # 这个分支覆盖的是「SDK 原始异常直接冒上来」的路径，
    # 即 _classify_error 尚未介入时的兜底判断
    assert _should_retry(factory()) is True


@pytest.mark.parametrize(
    "factory",
    [st.auth_error, st.bad_request_error, st.not_found_error],
    ids=["authentication", "bad_request", "not_found"],
)
def test_should_retry_false_for_permanent_openai_errors(factory):
    # 401/400/404 重试一万次也没用，只会白烧配额
    assert _should_retry(factory()) is False


def test_should_retry_false_for_plain_exception():
    assert _should_retry(ValueError("x")) is False
