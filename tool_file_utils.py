#面试：为什么要把这个功能单独拿出来。一开始想让他有多种功能想把它写成类的形式但是后来考虑到可以用传入不同的参数来实现完成不同的功能
#=======================================================
#tool_file_utils.py
#输入文件名或者路径判断是否有这个文件，如果有则返回True或者返回完整路径如果没有的话选择是生成文件还是说是返回rsais。
#依赖pathlib，os
#
#=======================================================
from pathlib import Path
import json
_PROJECT_ROOT = Path(__file__).resolve().parent
FAISS_DIR = _PROJECT_ROOT / "faiss_index"
DOC_DIR = _PROJECT_ROOT/"doc"

class PathHelper:
    def __init__(self,path):
        self.path = Path(path)

    def get_file_name(self):
        """获取文件无后缀名称"""
        return self.path.stem

    def get_doc_path(self) ->Path:
        """
        判断是否为绝对路径
        自动拼接路径，返回绝对路径
        """
        if self.path.is_absolute():#判断是否为绝对路径
            if self.path.exists():
                return self.path
            else:
                raise ValueError("没有找到需要解析的文件")
        file_path =_PROJECT_ROOT/self.path
        if file_path.exists():
            return file_path
        raise ValueError("没有找到需要解析的文件")
    #一重保险无论是以什么形式传进来都能给处理不会出错
    #这里没有细分os 和path后期改善一下
def get_doc_path(file) ->Path:
        """
        判断是否为绝对路径
        自动拼接路径，返回绝对路径
        """
        path = Path(file)
        if path.is_absolute():#判断是否为绝对路径
            if path.exists():
                return path
            else:
                raise ValueError("没有找到需要解析的文件")
        file_path =_PROJECT_ROOT/path
        if file_path.exists():
            return file_path
        raise ValueError("没有找到需要解析的文件")    

def load(self):
    try:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"files": []}
    except json.JSONDecodeError:
        print(f"manifest 文件损坏，重置为空: {self.manifest_path}")
        return {"files": []}
    except Exception as e:
        print(f"读取 manifest 失败: {e}")
        return {"files": []}

"""def read_file(path,form,encoding="utf-8"):
    try:
        with open(path,form,encoding=encoding) as f:
            return json.load(f)
    except FileNotFoundError:
    except json.JSONDecodeError:
    except Exception as e:"""
        