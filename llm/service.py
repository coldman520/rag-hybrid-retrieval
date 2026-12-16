"""
封装LLM调用：错误分类 + 重试策略 + 多线程调用 + 日志存储

"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from logger import logger
from typing import Any

import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from llm.client import LLMClient
from config.Config import llmfig,LLMconfig
from llm.errors import (
    AuthenticationError,
    BadRequestError,
    ContextLengthError,
    TimeoutError,
    RateLimitError,
    LLMError,
    ServiceUnavailableError,
    ResponseParseError,
)

def _classify_error(exc: Exception)->LLMError:
    """错误分类，把SDK异常翻译成业务异常。
    换厂商SDK时只需要改写此处
    """
    if isinstance(exc,openai.AuthenticationError):
        return AuthenticationError("API Key 无效或过期",cause=exc)
    if isinstance(exc,openai.PermissionDeniedError):
        return AuthenticationError("账号无权访问该模型",cause=exc)
    if isinstance(exc,openai.NotFoundError):
        return AuthenticationError("模型名称不存在",cause=exc)
    if isinstance(exc,openai.RateLimitError):
        return RateLimitError("触发限流或配额不足",retryable=True,cause=exc)
    if isinstance(exc,openai.BadRequestError):
        msg = str(exc)
        if  "context_length" in msg or "maximum context" in msg:
            return ContextLengthError("上下文超出限制",cause=exc)
        return BadRequestError(f"请求参数非法{msg}",cause=exc)
    if isinstance(exc,openai.APITimeoutError):
        return TimeoutError("请求超时",retryable=True,cause=exc)
    if isinstance(exc,openai.APIConnectionError):
        return TimeoutError("网络连接失败",retryable=True,cause=exc)
    if isinstance(exc,openai.InternalServerError):
        return ServiceUnavailableError("服务器故障",retryable=True,cause=exc)
    return LLMError(f"未知错误{str(exc)}",cause=exc)    

def _should_retry(exc: Exception) -> bool:
    """重试判定，判断异常是否值得重试"""
    if isinstance(exc,LLMError):
        return exc.retryable
    #捕捉瞬态错误，防新增，放超边界
    return isinstance(
        exc,
        (openai.APITimeoutError, openai.APIConnectionError,
         openai.RateLimitError, openai.InternalServerError)
        
    )

class LLMService:
    """LLM业务类，传入配置变量返回结果"""

    def __init__(self,llmfig:LLMconfig):
        self._llmfig = llmfig
        self._client = LLMClient.get_client(llmfig)


    def _call_with_retry(self,func,*args,**kwargs) -> Any:
        """统一重试入口：指数退避 + 随机抖动，只重试可恢复错误。"""
        retrying = Retrying(
            retry=retry_if_exception(_should_retry),
            wait=wait_random_exponential(
                multiplier=self._llmfig.retry_base_seconds,
                max=self._llmfig.retry_max_seconds,
            ),
            stop=stop_after_attempt(self._llmfig.max_retries),
            reraise=True,
        )
        return retrying(func,*args,**kwargs)

    def chat(
            self,
            query:str,
            *,
            context: str = "",
            prompt_system:str = "你是一个助手"    
    ) -> str:
        """接口调用总入口，自动重试退免。"""
        return self._call_with_retry(
            self._chat_once,query,context,prompt_system
        )

    
    def _chat_once(
        self,
        query:str,  
        context,
        prompt_system:str    
    ) -> str | dict[str,Any]:
        prompt = ChatPromptTemplate.from_messages([
                ("system",prompt_system + "{context}"),
                ("user","{query}")
        ])
        chain = prompt |self._client|StrOutputParser()
        try:
            result = chain.invoke({"query":query,"context":context})

        except openai.OpenAIError as e:
            exc = _classify_error(e)
            logger.debug(f"{exc}")
            raise exc from e
        if not result:
            raise ResponseParseError("模型返回空内容",retryable=True)
                
        return result

if __name__ == "__main__":
    client = LLMService(llmfig)
    resp = client.chat("你好",prompt_system="nishiyigeaizhushou")
    print(resp)