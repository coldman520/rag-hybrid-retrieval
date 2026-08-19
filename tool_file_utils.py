#面试：为什么要把这个功能单独拿出来。一开始想让他有多种功能想把它写成类的形式但是后来考虑到可以用传入不同的参数来实现完成不同的功能
#=======================================================
#tool_file_utils.py
#输入文件名或者路径判断是否有这个文件，如果有则返回True或者返回完整路径如果没有的话选择是生成文件还是说是返回rsais。
#依赖pathlib，os
#
#=======================================================
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
FAISS_DIR = _PROJECT_ROOT / "faiss_index"
DOC_DIR = _PROJECT_ROOT/"doc"

def get_doc_path(docname):
    """
    自动拼接路径，返回绝对路径
    """
    file_path = _PROJECT_ROOT/docname
    if os.path.exists(file_path):
        return file_path
    raise ValueError("没有找到需要解析的文件")

        
    