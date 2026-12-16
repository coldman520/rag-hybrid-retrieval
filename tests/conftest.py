"""全局 fixture。

三条纪律：
1. 本文件任何 fixture 都不得发起真实网络请求；
2. 重试间隔统一压到毫秒级，避免指数退避把用例拖成几十秒；
3. sys.path 只在此处修补一次，测试文件里不再写 sys.path.append。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 兜底：仅有当 .env 缺失时才造占位 key。
# 注意不能无条件 setdefault——环境变量优先级高于 .env，
# 无条件设置会把真实 key 顶掉，导致集成用例拿假 key 去请求。
_ENV_FILE = PROJECT_ROOT / "config" / ".env"
if not _ENV_FILE.exists() and "DEEPSEEK_API_KEY" not in os.environ:
    os.environ["DEEPSEEK_API_KEY"] = "sk-test-placeholder"


@pytest.fixture
def llm_cfg():
    """不触网的配置实例，重试间隔压到毫秒级。

    显式传参优先于 .env，因此不会读到真实配置里的 1 秒起步退避。
    """
    from config.Config import LLMconfig  #延迟导入。

    return LLMconfig(
        deepseek_api_key="sk-test-fake",
        max_retries=3,
        retry_base_seconds=0.001,
        retry_max_seconds=0.01,
    )
