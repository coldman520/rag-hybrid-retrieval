from mineru.cli.common import do_parse
import os
import json
import hashlib
from tool_file_utils import get_doc_path
from pathlib import Path
__PROJECT_RPPT = Path(__file__).resolve().parent
output_dir =__PROJECT_RPPT/"output_dir"
manifest_dir = output_dir/"mansfest.json"

class DocumentTracker:
    """文件追踪器——记录哪些文件已经被处理过"""
    
    def __init__(self, manifest_path=output_dir/"manifest.json"):
        self.manifest_path = Path(manifest_path)
        self.manifest = self.load()
    
    def load(self):
        if self.manifest_path.exists():
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"files": []}
    
    def save(self):
        """写回 manifest，确保父目录存在"""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2, ensure_ascii=False)
    
    def get_file_md5(self, file_path):
        """获取某个文件的MD5"""
        with open(file_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def get_processed_md5(self, file_path):
        """获取某个文件在 manifest 里记录的 MD5"""
        for entry in self.manifest["files"]:
            if entry["path"] == str(file_path):
                return entry["md5"]
        return None
    #json格式可以用这个吗
    def is_new_or_changed(self, file_path):
        """判断文件是否是新文件或内容发生了变化"""
        current_md5 = self.get_file_md5(file_path)
        recorded_md5 = self.get_processed_md5(file_path)
        
        if recorded_md5 is None:
            return True, "new"  # 从未见过
        if current_md5 != recorded_md5:
            return True, "changed"  # 内容变了
        return False, "unchanged"  # 没变化
    
    def mark_processed(self, file_path, chunk_ids):
        """记录文件已处理"""
        current_md5 = self.get_file_md5(file_path)
        
        # 删除旧的记录
        self.manifest["files"] = [
            entry for entry in self.manifest["files"]
            if entry["path"] != str(file_path)
        ]
        
        # 添加新记录
        self.manifest["files"].append({
            "path": str(file_path),
            "md5": current_md5,
            "chunk_ids": chunk_ids,
            "processed_at": str(Path(file_path).stat().st_mtime)   #记录这个文件的最后修改时间
            #.stat()获得他的原数据，.st_mtime	从元数据里取出 modification time（最后修改时间）str(...)	把时间戳转成字符串，方便存进 JSON
        })
        self.save()


def find_md_file(output_dir):
    """
    在 output_dir 目录下递归搜索，返回第一个找到的 .md 文件路径
    """
    for dirpath, dirnames, filenames in os.walk(output_dir):
        for f in filenames:
            if f.endswith('.md'):
                return os.path.join(dirpath, f)
    return None



def file_parse(filename):
    """传入文件名自动解析返回解析完Markdown文件地址"""
    
    
    file_general = []
    file_general.append(get_doc_path(filename)) 
    
    for path in file_general:
        with open(path,"rb") as f:
            pdf_bytes_list = f.read()
            pdf_file_names = os.path.splitext(os.path.basename(path))
            file_dirname = pdf_file_names[0]
        do_parse(
            output_dir=output_dir,
            pdf_file_names=[file_dirname],
            pdf_bytes_list=[pdf_bytes_list],
            p_lang_list=['ch'],
            backend='hybrid-engine',
            parse_method='auto',
            formula_enable=True,
            table_enable=True,
            start_page_id=0,
            end_page_id=None
        )
    return find_md_file(output_dir)

def tool_file_parse(filename):
    file_path = get_doc_path(filename)
    tracker = DocumentTracker(manifest_dir)
    booler,analyes =tracker.is_new_or_changed(file_path)#这个命名函数使用频率太高了看看怎么去改比较好
    if booler == False:
        print("文件已被处理过，直接输出md")
        md_path = find_md_file(output_dir)
        return md_path
    print("文件首次加载，正在解析文件")
    md_path = file_parse(filename)
    tracker.mark_processed(file_path,1)
    return md_path
if __name__=="__main__":
 #   user_file_input = input("输入文件名")
  #  file_general = join_path(user_file_input)
  a = tool_file_parse("《WEB基础》项目文档.pdf")
  print("输出路径为",a)
  