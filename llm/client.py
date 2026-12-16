"""线程安全同一时刻只能创建一个线程"""

import threading

from langchain_openai import ChatOpenAI

from pydantic_settings import BaseSettings

class LLMClient():
    _lock = threading.Lock()
    _client : ChatOpenAI | None = None

    @classmethod
    def get_client(cls,llmfig:BaseSettings)->ChatOpenAI:
        if cls._client is None:
            with cls._lock:
                if cls._client is None:
                    cls._client = ChatOpenAI(
                        temperature=llmfig.temperature,
                        api_key=llmfig.deepseek_api_key,
                        base_url=llmfig.base_url,
                        model=llmfig.model
                    )
        return cls._client