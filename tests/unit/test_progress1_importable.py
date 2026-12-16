"""progress1.py 的可导入性哨兵。

现状：这个模块导入即失败，因此它内部的 zh_tokenizer、
get_TextSplitter_data、get_answer 等逻辑目前一条都测不到。

失败原因（两处叠加）：
1. 第 15-20 行用的是 `from .tool_file_utils import ...` 这类相对导入，
   要求模块处于包上下文；而项目根目录不是包，直接 import 必然报
   "attempted relative import with no known parent package"。
2. 第 19 行 `from .openai.service import LLMService` 路径写错，
   真实模块是 `llm.service`（目录叫 llm，不叫 openai）。就算放进包里
   解决了相对导入，仍会 ModuleNotFoundError。

这里用「命令式 xfail」把它钉住：
现在失败 = 预期内，测试整体保持绿色；
将来一旦有人修好导入路径，就会走到真正的 import，
若那时仍失败会变成普通红，强迫他回来补上真正的行为测试。

注意先做源码静态检查再决定要不要 import：
直接 import 会把 jieba 词典一起加载进来，白白多花十几秒。
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

PROGRESS1 = Path(__file__).resolve().parents[2] / "progress1.py"


def test_progress1_is_importable():
    source = PROGRESS1.read_text(encoding="utf-8", errors="ignore")

    if "from .openai.service" in source:
        pytest.xfail(
            "导入路径写错：from .openai.service 应为 from .llm.service，且相对导入缺少包上下文"
        )

    importlib.import_module("progress1")
