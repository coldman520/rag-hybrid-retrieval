import os
import sys
import hashlib
import json
from pathlib import Path
import jieba
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from tool_file_utils import get_doc_path
from tool_parse import tool_file_parse

try:
    import torch

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent
FAISS_DIR = _PROJECT_ROOT / "faiss_index"
DOC_DIR = _PROJECT_ROOT/"doc"
MANIFEST_DIR = _PROJECT_ROOT/FAISS_DIR/"manifest.json"
K = 5

class DocumentTracker:
    """文件追踪器——记录哪些文件已经被处理过"""
    
    def __init__(self, manifest_path="faiss_index/manifest.json"):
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




def zh_tokenizer(text: str) -> list[str]:
    return [w for w in jieba.cut(text) if w.strip()]
#======================tool_rag=============================



def get_chunks(docname) ->RecursiveCharacterTextSplitter:
    """输入文件名称自动拼接路径得出chunks"""
    
    loader = TextLoader(get_doc_path(docname), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20,
        separators=["\n\n","\n","。"," "]
        )
    chunks = splitter.split_documents(documents)
    return chunks
def get_embeddings() ->HuggingFaceEmbeddings:
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-zh-v1.5",
        model_kwargs={'device':DEVICE},
        encode_kwargs={'normalize_embeddings':True}
        )
    return embeddings
def get_answer()
    #=======混合检索========
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k":K})
    bm25_retriever = BM25Retriever.from_documents(chunks,preprocess_func=zh_tokenizer)
    bm25_retriever.k = K

    retriever = EnsembleRetriever(
        retrievers=[vector_retriever,bm25_retriever],
        weights=[0.5,0.5]
    )
    message = retriever.invoke(query)
    chain = prompt|talk|StrOutputParser()
    results = chain.invoke({"query":query,"message":message})
    return results

def get_rag_results(query,docname):
    tracker = DocumentTracker(MANIFEST_DIR)
    is_true,status= tracker.is_new_or_changed(get_doc_path(docname))
    if status == "unchanged":
        print("规则文件已载入")
        results = tool_rag(query,docname)
        return results

    else:
        if status == "new" or status == "changed":
            tracker.mark_processed(get_doc_path(docname),1)
            results = tool_rag(query,docname)
            return results
if __name__=="__main__":
    p=input("输入问题")
    a = get_rag_results(p,"doc_store.txt")
    print(a)
    talk = ChatOpenAI(
            temperature=0,
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
            model="deepseek-v4-flash"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system","根据一下的资料回答用户的问题，如果没有对应的资料千万不要瞎编{message}"),
            ("user","{query}")
        ])

        if os.path.exists(FAISS_DIR/"index.faiss"):
        print("从硬盘加载向量库")
        vectorstore = FAISS.load_local(FAISS_DIR,embeddings,allow_dangerous_deserialization=True)
    else:
        print("首次运行，构建向量库")
        vectorstore = FAISS.from_documents(chunks,embeddings)
        vectorstore.save_local(FAISS_DIR)
