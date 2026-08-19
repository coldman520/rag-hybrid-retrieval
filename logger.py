import traceback
import logging
import sys
import time
from pathlib import Path
from logging.handlers import RotatingFileHandler
from functools import wraps

_PROJECT_ROOT = Path(__file__).resolve().parent
_DATA_DIR = _PROJECT_ROOT/"data"
_DATA_DIR.mkdir(parents=True,exist_ok=True)

logger_parse = logging.getLogger("parse")
logger_parse.setLevel(logging.DEBUG)

if not logger_parse.handlers:
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s-[%(levelname)s]-%(message)s-%(name)s",datefmt="%y-%m-%d %H:%M:%S"))
    logger_parse.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        _DATA_DIR/"logger.log",
        maxBytes=5*1024*1024,
        backupCount=10,
        encoding="utf-8"
        )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s-[%(levelname)s]-%(message)s-%(name)s",datefmt="%y-%m-%d %H:%M:%S"))
    logger_parse.addHandler(file_handler)
#检查文件头如果没有那么就初始化

def log_exception(func):
    """装饰器：自动捕获异常并记录完整堆栈"""
    @wraps(func)
    def wrapper(*args,**kwargs):
        try:
            return func(*args,**kwargs)
        except Exception:
            logger_parse.error("异常发生在%s",func.__name__)
            logger_parse.error(traceback.format_exc())
            raise
    return wrapper


def log_time(func):
    """装饰词：自动记录函数执行耗时"""
    @wraps(func)
    def wrapper(*args,**kwargs):
        start = time.perf_counter()
        result = func(*args,**kwargs)
        elapsed = time.perf_counter() - start
        logger_parse.info("%s执行完成，耗时%.2f秒",func.__name__,elapsed)
        return result
    return wrapper

def log_io(func):
    """装饰器：记录函数入参和返回值（LLM调用专用）"""
    @wraps(func)
    def wrapper(*args,**kwargs):
        logger_parse.debug("调用%s,入参：%s",func.__name__,str((args,kwargs))[:200])#str() 的签名是 str(object, encoding='utf-8', errors='strict')。
        result = func(*args,**kwargs)
        logger_parse.debug("调用%s,返回：%s",func.__name__,str(result)[:200])
        return result
    return wrapper
