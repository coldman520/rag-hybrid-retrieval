"""
统一异常体系，统一报错拦截，防止后期换业务时带来的代码变动，
retryable检测，监视进行重试策略。
"""



class LLMError(Exception):
    """所有 LLM 的调用错误基类"""
    def __init__(
            self,
            message: str,
            *,
            retryable: bool = False,
            cause: Exception|None = None,    
    ):
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.cause = cause

    def __str__(self):
        
        detial = f"(cause:{type(self.cause)}{self.cause})" if self.cause else ""
        return f"{self.message},{detial}"

class AuthenticationError(LLMError):
    """401/403：API Key 无效或没有权限。重试无意义，必须人工介入。"""


class RateLimitError(LLMError):
    """429：触发限流或配额不足。应退避重试，尊重 Retry-After 头。"""


class ContextLengthError(LLMError):
    """400 context_length_exceeded：输入超出模型上下文长度。
    这不是重试能解决的，需要上层截断/压缩/摘要后重发。"""


class BadRequestError(LLMError):
    """400/422：请求参数非法或内容被安全策略拒绝。属于代码 bug 或 prompt 问题。"""


class TimeoutError(LLMError):
    """超时（连接超时/读取超时）：网络慢或服务端忙，可退避重试。"""


class ServiceUnavailableError(LLMError):
    """500/502/503/504：服务端故障，可退避重试。"""


class ResponseParseError(LLMError):
    """模型返回了无法解析的内容（空内容 / JSON 解析失败）。
    可有限重试，重试仍失败则交给上层走修复逻辑。"""



if __name__ == "__main__":
#测试用例
    class zore(LLMError):
        """
        """


    def classic_error(exc: Exception)->LLMError:
        if isinstance(exc,ZeroDivisionError):
            return zore("除数不能为0",primal_cause=exc)

    try:
        1/0
    except Exception as e:
        print(f"{classic_error(e)}")