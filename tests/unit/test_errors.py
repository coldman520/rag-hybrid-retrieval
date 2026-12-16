"""llm/errors.py：异常体系的契约测试。

这一层零依赖、零网络，是整个测试金字塔的底座。
重点验证三件事：
1. 所有业务异常都是 LLMError，便于上层统一捕获；
2. 默认 retryable 为 False（安全默认：不确定可重试就别重试）；
3. retryable / cause 能被显式覆盖并原样保留。
"""

from __future__ import annotations

import pytest

from llm.errors import (
    AuthenticationError,
    BadRequestError,
    ContextLengthError,
    LLMError,
    RateLimitError,
    ResponseParseError,
    ServiceUnavailableError,
    TimeoutError,
)

# 业务异常共 7 个子类，全部列出而不是抽样，
# 避免将来新增子类时漏测（漏测的代价是上层 except 分支悄悄失效）。
SUBCLASSES = [
    AuthenticationError,
    RateLimitError,
    ContextLengthError,
    BadRequestError,
    TimeoutError,
    ServiceUnavailableError,
    ResponseParseError,
]

SUBCLASS_IDS = [cls.__name__ for cls in SUBCLASSES]


def test_default_message_only():
    err = LLMError("boom")

    assert err.message == "boom"
    assert err.retryable is False
    assert err.cause is None


def test_retryable_override_is_kept():
    err = LLMError("boom", retryable=True)

    assert err.retryable is True


def test_cause_is_kept_by_identity():
    inner = ValueError("inner")

    err = LLMError("boom", cause=inner)

    # 用 is 而非 ==：要确认是同一个异常对象，而不是内容相等的另一个对象
    assert err.cause is inner


def test_is_exception_subclass():
    assert isinstance(LLMError("boom"), Exception)


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
def test_subclass_is_llm_error(cls):
    # 用 isinstance 判断类型归属，不用 == 比较实例与类
    assert isinstance(cls("x"), LLMError)


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
def test_subclass_default_not_retryable(cls):
    assert cls("x").retryable is False


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
def test_subclass_accepts_retryable_override(cls):
    assert cls("x", retryable=True).retryable is True


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
def test_subclass_accepts_cause(cls):
    inner = ValueError("inner")

    assert cls("x", cause=inner).cause is inner


def test_str_contains_message():
    assert "boom" in str(LLMError("boom"))


def test_str_contains_cause_type_when_present():
    text = str(LLMError("boom", cause=ValueError("inner")))

    assert "ValueError" in text


@pytest.mark.xfail(
    reason="已知缺陷：__str__ 在无 cause 时仍拼上分隔逗号，输出 'boom,' 而非 'boom'",
    strict=True,
)
def test_str_without_cause_has_no_trailing_comma():
    assert str(LLMError("boom")) == "boom"
