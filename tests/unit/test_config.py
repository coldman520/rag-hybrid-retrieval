"""config/Config.py：配置模型。

注意这里测的是「配置模型」而不是「模块级单例 llmfig」：
llmfig 在导入时就会读 .env，属于设计缺陷（导入即产生副作用），
测试它等于把环境差异引进来。所以统一用 `_env_file=None` 隔离。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from config.Config import LLMconfig


@pytest.fixture
def make_cfg():
    """不读 .env 的配置工厂，保证用例与环境文件解耦。"""

    def _make(**overrides):
        params = {"_env_file": None, "deepseek_api_key": "sk-test-fake"}
        params.update(overrides)
        return LLMconfig(**params)

    return _make


def test_defaults(make_cfg):
    cfg = make_cfg()

    assert cfg.model == "deepseek-v4-flash"
    assert cfg.temperature == 0
    assert cfg.base_url == "https://api.deepseek.com"
    assert cfg.max_retries == 5
    assert cfg.retry_base_seconds == 1.0
    assert cfg.retry_max_seconds == 30.0


def test_api_key_is_required(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        LLMconfig(_env_file=None)


def test_api_key_is_kept(make_cfg):
    assert make_cfg(deepseek_api_key="sk-abc").deepseek_api_key == "sk-abc"


@pytest.mark.parametrize(
    "field, value",
    [
        ("model", "another-model"),
        ("temperature", 0.7),
        ("base_url", "https://example.com"),
        ("max_retries", 1),
        ("retry_base_seconds", 0.01),
        ("retry_max_seconds", 0.2),
    ],
)
def test_fields_are_overridable(make_cfg, field, value):
    assert getattr(make_cfg(**{field: value}), field) == value


def test_retry_window_is_consistent(make_cfg):
    cfg = make_cfg(retry_base_seconds=0.5, retry_max_seconds=10.0)

    # 退避上限应不小于起始值，否则 wait_random_exponential 的区间会被压成负向
    assert cfg.retry_max_seconds >= cfg.retry_base_seconds
