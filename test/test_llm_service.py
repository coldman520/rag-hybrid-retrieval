import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import pytest
from config.Config import llmfig

from llm.errors import (
    AuthenticationError,
    RateLimitError,
    TimeoutError,
    BadRequestError,
    ContextLengthError,
    ServiceUnavailableError,
    LLMError,    
)
from llm.service import (
    LLMService,
    _should_retry,
    _classify_error
)

import httpx
import openai

from llm.client import LLMClient
from langchain_core.runnables import RunnableLambda

def test_llm_reply():
    """检验返回返回类型为是，StrOutputParser"""
    talk = LLMService(llmfig)
    resp = talk.chat("你好",prompt_system="nishiyigeaizhushou")
    assert isinstance(resp, str) and resp.strip(), f"LLM 返回异常: {resp!r}"


@pytest.mark.parametrize("exc,expected",[
    (RateLimitError("限流", retryable=True), True),
    (AuthenticationError("key 失效"), False),
    (LLMError("未知错误"), False),
    (ValueError("外来异常"), False),
])
def test_should_retry(exc,expected):
    assert _should_retry(exc) is expected


SUBCLASSES = [AuthenticationError, RateLimitError]


@pytest.mark.parametrize("cls", SUBCLASSES)
def test_is_llm_error(cls):
    assert isinstance(cls("消息"), LLMError)


@pytest.mark.parametrize("cls", SUBCLASSES)
def test_default_not_retryable(cls):
    assert cls("消息").retryable is False

def make_req():
    return httpx.Request("POST","https://api.deepseek.com/chat/completions")

def make_resp(status: int):
    return httpx.Response(status,request = make_req())


@pytest.mark.parametrize("exc,expected_cls,expected_retry",[
    (openai.AuthenticationError("bad key", response=make_resp(401), body=None),
        AuthenticationError, False),
    (openai.PermissionDeniedError("no perm", response=make_resp(403), body=None),
        AuthenticationError, False),
    (openai.NotFoundError("no model", response=make_resp(404), body=None),
        AuthenticationError, False),
    (openai.RateLimitError("限流", response=make_resp(429), body=None),
        RateLimitError, True),
    (openai.APITimeoutError(make_req()),
        TimeoutError, True),
    (openai.APIConnectionError(request=make_req()),
        TimeoutError, True),
    (openai.InternalServerError("boom", response=make_resp(500), body=None),
        ServiceUnavailableError, True),  
])
def test_classify_error(exc,expected_cls,expected_retry):
    result = _classify_error(exc)
    assert isinstance(result,expected_cls)
    assert result.retryable is expected_retry



@pytest.mark.parametrize("message, expected_cls", [
    ("Error code: 400 - context_length_exceeded", ContextLengthError),
    ("This model's maximum context length is 8192 tokens", ContextLengthError),
    ("invalid parameter: temperature must be <= 2", BadRequestError),
])
def test_classify_bad_request(message, expected_cls):
    exc = openai.BadRequestError(message, response=make_resp(400), body=None)
    result = _classify_error(exc)

    assert isinstance(result, expected_cls)


def test_classify_unknown_error_falls_back():
    exc = ValueError("一个跟 openai 无关的错误")

    result = _classify_error(exc)

    assert type(result) is LLMError    # 必须是基类本身，不能是子类
    assert result.cause is exc    # 原始异常原样保留




@pytest.fixture
def make_service(monkeypatch):  #函数工厂
    """造一个 LLMService，但底层的client被替换成假模型。"""
    def _make(behavior,retry_base=0.001):
        fake = RunnableLambda(behavior)
        monkeypatch.setattr(LLMClient,"get_client",lambda*a,**k:fake)
        cfg = llmfig.model_copy(update={"retry_base_seconds":retry_base})   #复制配置，修改retry_base值快速检测
        return LLMService(cfg)
    return _make

def test_chat_returns_text(make_service):
    svc = make_service(lambda _: "假回答")

    assert svc.chat("你好") == "假回答"


@pytest.mark.parametrize("error,expected_exc",[
    (openai.AuthenticationError("key 无效", response=make_resp(401), body=None),AuthenticationError),
    (openai.PermissionDeniedError("账号无权访问该模型",response=make_resp(403),body=None),AuthenticationError),
    (openai.NotFoundError("模型名称不存在",response=make_resp(404),body=None),AuthenticationError),
    (openai.BadRequestError("Error code: 400 - context_length_exceeded",response=make_resp(400),body=None),ContextLengthError),
    (openai.BadRequestError("This model's maximum context length is 8192 tokens",response=make_resp(400),body=None),ContextLengthError),
    (openai.BadRequestError("invalid parameter: temperature must be <= 2",response=make_resp(400),body=None),BadRequestError),
])
def test_no_retry_on_auth_error(make_service,error,expected_exc):
    """client调用中的异常不重试策略"""
    calls = {"n": 0}

    def behavior(_):
        calls["n"] += 1
        raise error

    svc = make_service(behavior)

    with pytest.raises(expected_exc):
        svc.chat("你好")

    assert calls["n"] == 1          # ← 核心断言


@pytest.mark.parametrize("error,expected_exc",[
    (openai.RateLimitError("限流", response=make_resp(429), body=None),RateLimitError),
    (openai.APITimeoutError(request=make_req()),TimeoutError),
    (openai.APIConnectionError(request=make_req()),TimeoutError),
    (openai.InternalServerError("服务器故障",response=make_resp(500), body=None),ServiceUnavailableError)
])
def test_retry_exhausts_limit(make_service,error,expected_exc,max_retries=5):
    """client调用中的异常重试策略，达到max_retries"""
    calls = {"n": 0}

    def behavior(_):
        calls["n"] += 1
        raise error

    svc = make_service(behavior)

    with pytest.raises(expected_exc):
        svc.chat("你好")

    assert calls["n"] == max_retries
