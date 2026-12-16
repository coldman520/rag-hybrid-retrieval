"""logger.py：三个装饰器。

装饰器最容易出的两类问题：
1. 忘了 functools.wraps，函数名/文档字符串被吞掉，排障时日志全是 wrapper；
2. 捕获异常后没重新抛出，把故障静默吞成 None。
这两点各有用例把关。
"""

from __future__ import annotations

import logging

import pytest

from logger import log_exception, log_io, log_time


def test_log_time_returns_wrapped_value():
    @log_time
    def add(a, b):
        return a + b

    assert add(1, 2) == 3


def test_log_time_preserves_metadata():
    @log_time
    def meaningful_name():
        """原始文档字符串"""

    assert meaningful_name.__name__ == "meaningful_name"
    assert meaningful_name.__doc__ == "原始文档字符串"


def test_log_time_forwards_kwargs():
    @log_time
    def greet(name, *, prefix="你好"):
        return f"{prefix},{name}"

    assert greet("老板", prefix="嗨") == "嗨,老板"


def test_log_time_writes_duration_log(caplog):
    @log_time
    def work():
        return "done"

    with caplog.at_level(logging.INFO, logger="progress"):
        work()

    assert "执行完成" in caplog.text


def test_log_io_returns_wrapped_value():
    @log_io
    def double(x):
        return x * 2

    assert double(3) == 6


def test_log_io_preserves_metadata():
    @log_io
    def load_manifest():
        """读取清单"""

    assert load_manifest.__name__ == "load_manifest"
    assert load_manifest.__doc__ == "读取清单"


def test_log_io_logs_call_and_return(caplog):
    @log_io
    def echo(x):
        return x

    with caplog.at_level(logging.DEBUG, logger="progress"):
        echo("报文")

    assert "调用echo" in caplog.text
    assert "报文" in caplog.text


def test_log_exception_returns_value_on_success():
    @log_exception
    def fine():
        return 42

    assert fine() == 42


def test_log_exception_reraises_same_object():
    @log_exception
    def boom():
        raise ValueError("炸了")

    with pytest.raises(ValueError) as excinfo:
        boom()

    assert str(excinfo.value) == "炸了"


def test_log_exception_logs_traceback(caplog):
    @log_exception
    def boom():
        raise RuntimeError("坏了")

    with caplog.at_level(logging.ERROR, logger="progress"):
        with pytest.raises(RuntimeError):
            boom()

    assert "异常发生在boom" in caplog.text


def test_decorators_are_stackable():
    @log_exception
    @log_time
    @log_io
    def pipeline(x):
        return x + 1

    assert pipeline(1) == 2
    assert pipeline.__name__ == "pipeline"
