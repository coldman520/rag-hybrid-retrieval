---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: 45fe6da697a2e1d874606a69574fb0e4_7829116be41411f1b820525400de85a5
    ReservedCode1: ilUti4hNKwEJYrT/dJB7h2BpEg7c1OYzWeHFppqPOm9taQVeYzu5yOZ+s8hLNAGdEzzzv7IjFvgyQbR/l1UBsho2PZDQ52TedSOIYLQxduxt0QaQM/d4+LnRtag3b+eTfk3TGYWoRqn+ZWHFMAirS44Mj9ymzBIAxDy9gb6jg08zu6T9YGMs+lPkfmo=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: 45fe6da697a2e1d874606a69574fb0e4_7829116be41411f1b820525400de85a5
    ReservedCode2: ilUti4hNKwEJYrT/dJB7h2BpEg7c1OYzWeHFppqPOm9taQVeYzu5yOZ+s8hLNAGdEzzzv7IjFvgyQbR/l1UBsho2PZDQ52TedSOIYLQxduxt0QaQM/d4+LnRtag3b+eTfk3TGYWoRqn+ZWHFMAirS44Mj9ymzBIAxDy9gb6jg08zu6T9YGMs+lPkfmo=
---

# 测试套件说明

## 目录结构

```
tests/
├── conftest.py            # 全局修补 sys.path、提供 llm_cfg fixture
├── support.py             # openai 异常与 httpx 报文的构造工厂
├── unit/                  # 单元测试：零网络、零外部服务，可离线全跑
│   ├── test_errors.py            业务异常体系
│   ├── test_service_classify.py  _classify_error / _should_retry 分支
│   ├── test_service_chat.py      chat 重试控制流（假 client）
│   ├── test_client.py            ChatOpenAI 单例
│   ├── test_config.py            配置模型
│   ├── test_logger.py            三个日志装饰器
│   ├── test_path_helper.py       路径解析
│   ├── test_document_tracker.py  增量追踪
│   ├── test_tool_file_parse.py   解析分支控制
│   └── test_progress1_importable.py  可导入性哨兵
└── integration/           # 集成测试：真调 DeepSeek，默认不收集
    └── test_llm_live.py
```

## 常用命令

```bash
pytest                          # 只跑单元测试（默认，不烧配额）
pytest -m integration           # 只跑集成测试（真联网）
pytest tests/unit/test_service_chat.py -v    # 跑单个文件
pytest -k "retry"               # 按名称过滤
pytest --strict-markers         # 已默认开启
```

## 分层规则

- **unit/**：不发起任何网络请求，不读真实 `.env`，不碰真实 `output_dir`。
  一律用 `tmp_path`、`monkeypatch`、假 client 隔离。
- **integration/**：允许真调 API，但必须打 `@pytest.mark.integration`。
  默认 `addopts = -m "not integration"` 已排除，只有显式指定才跑。

判断依据：**被测函数的输入是异常对象 → 直接造异常；输入是 HTTP 请求 → 用 transport mock。**

## 已固化的设计契约（改动代码时留意）

| 契约 | 守护用例 |
|---|---|
| 所有业务异常默认 `retryable=False` | `test_errors.py::test_default_not_retryable` |
| 鉴权类错误只调用一次，不重试 | `test_service_chat.py::test_chat_does_not_retry_authentication_error` |
| 重试总次数 = `max_retries`，不是「额外重试次数」 | `test_chat_stops_at_max_retries` |
| 空响应视为可重试异常 | `test_chat_raises_parse_error_on_empty_reply` |
| 路径不存在抛 `ValueError`，不返回 None | `test_path_helper.py` |
| 解析过的文件不重复解析 | `test_tool_file_parse.py` |
| `ChatOpenAI` 是进程级单例，配置只首次生效 | `test_client.py::test_second_distinct_config_is_ignored_once_cached` |

## 当前标红的已知问题

| 类型 | 位置 | 说明 |
|---|---|---|
| XFAIL | `errors.py::LLMError.__str__` | 无 cause 时仍拼上分隔逗号，输出 `boom,` |
| XFAIL | `progress1.py` | `from .openai.service` 路径写错（应为 `.llm.service`），且相对导入缺包上下文，模块完全无法导入 |
| 现状固定 | `tool_file_utils.load` | 末尾 `except Exception` 把编程错误也吞成空骨架 |
| 现状固定 | `config/Config.py` | 模块级 `llmfig = LLMconfig()` 导入即读 `.env`，属导入副作用 |

## 待补覆盖

- `_should_retry` 对 openai 瞬态异常直接传入的分支（正常经 `_classify_error` 后已转换为业务异常）
- `chat()` 在 transport 层（`httpx.MockTransport`）的端到端错误映射，用于验证 SDK 版本升级后状态码映射是否变化
*（内容由AI生成，仅供参考）*
