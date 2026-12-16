"""测试公共构件：HTTP 桩与 openai 异常工厂。

为什么集中在这里：
1. openai 各异常子类构造签名不同（见 docstring），散落各处极易写错；
2. 在 parametrize 的列表里直接构造异常 = 导入期就执行，
   一旦签名写错整批用例会在 collection 阶段挂掉（ERROR 不是 FAILED）；
   因此统一提供**工厂函数**，由用例体内调用，把构造推迟到执行期。
"""

from __future__ import annotations

import httpx
import openai

API_URL = "https://api.deepseek.com/chat/completions"


def build_request() -> httpx.Request:
    """openai 的 APITimeoutError / APIConnectionError 只需要 request。"""
    return httpx.Request("POST", API_URL)


def build_response(status_code: int) -> httpx.Response:
    """状态码类异常（401/403/404/400/429/500）需要 response。"""
    return httpx.Response(status_code, request=build_request())


def auth_error() -> openai.AuthenticationError:
    """401：API Key 无效。"""
    return openai.AuthenticationError(
        "Invalid API key", response=build_response(401), body=None
    )


def permission_denied_error() -> openai.PermissionDeniedError:
    """403：账号无权访问该模型。"""
    return openai.PermissionDeniedError(
        "Permission denied", response=build_response(403), body=None
    )


def not_found_error() -> openai.NotFoundError:
    """404：模型名称不存在。"""
    return openai.NotFoundError(
        "The model does not exist", response=build_response(404), body=None
    )


def rate_limit_error() -> openai.RateLimitError:
    """429：限流，属瞬态错误。"""
    return openai.RateLimitError(
        "Rate limit reached", response=build_response(429), body=None
    )


def internal_error() -> openai.InternalServerError:
    """500：服务端故障，属瞬态错误。"""
    return openai.InternalServerError(
        "Internal server error", response=build_response(500), body=None
    )


def bad_request_error(message: str = "Invalid parameter") -> openai.BadRequestError:
    """400：参数非法；message 决定是否走上下文超限分支。"""
    return openai.BadRequestError(message, response=build_response(400), body=None)


def timeout_error() -> openai.APITimeoutError:
    """请求超时，只需要 request。"""
    return openai.APITimeoutError(request=build_request())


def connection_error() -> openai.APIConnectionError:
    """网络连不通，只需要 request。"""
    return openai.APIConnectionError(request=build_request())
