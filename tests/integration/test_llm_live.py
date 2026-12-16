"""真实调用 DeepSeek 的端到端用例。

与单元测试严格隔离：默认被 -m "not integration" 排除，
只有显式 `pytest -m integration` 才会执行，避免日常跑测试就烧配额。

它验证的是单元测试覆盖不到的一环：
提示词模板 + ChatOpenAI + StrOutputParser 三者拼装后能否真的走通。
"""

from __future__ import annotations

import pytest

from config.Config import llmfig
from llm.service import LLMService

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_real_chat_returns_non_empty_text():
    service = LLMService(llmfig)

    reply = service.chat("只回复两个字：收到")

    assert isinstance(reply, str)
    assert reply.strip()


def test_real_chat_follows_system_prompt():
    service = LLMService(llmfig)

    reply = service.chat(
        "用一个词描述你自己",
        prompt_system="你必须只输出一个中文词，不要标点。",
    )

    assert len(reply.strip()) <= 20
