import os
import sys
import hashlib
import json
from pathlib import Path
import jieba
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from pydantic_settings import BaseSettings
from tool_file_utils import get_doc_path
from tool_parse import tool_file_parse
from logger import logger
from logger import log_exception,log_time
from llm.service import LLMService
from config.Config import llmfig,settings,os_path

try:
    import torch

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

FAISS_DIR = os_path.FAISS_DIR
DOC_DIR = os_path.DOC_DIR
MANIFEST_DIR =os_path.MANIFEST_DIR
K = settings.k
CHUNK_SIZE=settings.chunk_size
CHUNK_OVERLAP=settings.chunk_overlap
SEPARATORS=["\n\n","\n","。"," "]
#存放配置参数，读取env如果没有则返回默认值

class DocumentTracker:
    """文件追踪器——记录哪些文件已经被处理过"""
    
    def __init__(self, manifest_path="faiss_index/manifest.json"):
        self.manifest_path = Path(manifest_path)
        self.manifest = self.load()
    
    def load(self):
        if not self.manifest_path.exists():
            return {"files": []}

        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.warning(f"manifest 损坏: {self.manifest_path}，重置为空")
            
            return {"files": []}
        except Exception as e:
            logger.error(f"读取 manifest 失败: {self.manifest_path}, 错误: {e}")
            raise  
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
    def get_processed_chunk_rule(self, file_path):
            """获取某个文件在 manifest 里记录的 chunk_rule"""
            for entry in self.manifest["files"]:
                if entry["path"] == str(file_path):
                    return entry["chunk_rule"]
            return None

    def is_new_or_changed(self, file_path):
        """
        判断是否是新文件，文件内容有没有变化，切分规则有无变化
        如果有变化则返回True，没有返回False
        """
        current_md5 = self.get_file_md5(file_path)
        recorded_md5 = self.get_processed_md5(file_path)
        current_chunk_rule = get_TextSplitter_data()
        recorded_chunk_rule = self.get_processed_chunk_rule(file_path)
        if recorded_md5 is None:
            return True, "new"  # 从未见过
        if current_md5 != recorded_md5:
            return True, "changed"  # 内容变了
        if current_chunk_rule == recorded_chunk_rule:#判断chunk_id是否相同
            return False, "unchanged"  # 没变化
        return True,"id_changed"
    
    def mark_processed(self, file_path):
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
            "chunk_rule": get_TextSplitter_data(),
            "processed_at": str(Path(file_path).stat().st_mtime)   #记录这个文件的最后修改时间
            #.stat()获得他的原数据，.st_mtime	从元数据里取出 modification time（最后修改时间）str(...)	把时间戳转成字符串，方便存进 JSON
        })
        self.save()



#======================tool_rag=============================


def zh_tokenizer(text: str) -> list[str]:
    return [w for w in jieba.cut(text) if w.strip()]

def get_TextSplitter_data():
    return {
        "chunk_size":CHUNK_SIZE,
        "chunk_overlap":CHUNK_OVERLAP,
        "separators":SEPARATORS
    }
embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={'device':DEVICE},
        encode_kwargs={'normalize_embeddings':True}
        )


def build_vectorstore(path):
    """
    输入文件名称自动拼接路径建立对应的向量数据库
    
    """
    filename = Path(path).stem
    loader = TextLoader(get_doc_path(path), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS
        )
    chunks = splitter.split_documents(documents)
    logger.info("首次运行建立向量数据库")
    vectorstore = FAISS.from_documents(chunks,embeddings)
    vectorstore.save_local(FAISS_DIR/filename)
    logger.info("向量数据库建立成功")


def get_answer(query,path):
    filename = Path(path).stem
    talk = LLMService(llmfig)

    prompt = ChatPromptTemplate.from_messages([
        ("system","根据一下的资料回答用户的问题，如果没有对应的资料千万不要瞎编{message}"),
        ("user","{query}")
    ])

    vectorstore = FAISS.load_local(FAISS_DIR/filename,embeddings,allow_dangerous_deserialization=True)
    chunks = list(vectorstore.docstore._dict.values())
    #从向量数据库中取出chunks
    #=======混合检索========
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k":K})
    bm25_retriever = BM25Retriever.from_documents(chunks,preprocess_func=zh_tokenizer)
    bm25_retriever.k = K

    retriever = EnsembleRetriever(
        retrievers=[vector_retriever,bm25_retriever],
        weights=[0.5,0.5]
    )
    message = retriever.invoke(query)
    results = talk.chat(query,context=message,prompt_system="根据一下的资料回答用户的问题，如果没有对应的资料千万不要瞎编")
    logger.info(f"执行语句花费token：{results.usage_metadata}")
    return results.content

def run(query,path):
    filename =Path(path).stem
    file_path = get_doc_path(path)
    tracker = DocumentTracker(MANIFEST_DIR)
    is_true,status= tracker.is_new_or_changed(file_path)
    if not is_true:
        if Path(FAISS_DIR/filename/"index.faiss").exists():
            logger.debug("规则文件已载入直接从向量数据库里导入")
            results = get_answer(query,path)
            return results
    logger.debug("规则文件已变或没有规则文件执行build_vectorstore")
    build_vectorstore(path)
    tracker.mark_processed(file_path)
    results = get_answer(query,path)
    return results
@log_time
@log_exception
def get_rag_results(query,path):
    FileType = [".txt",".md",".json",".log"]
    if Path(path).suffix in FileType:
        logger.info("文件为文本文件直接读取")
        return run(query,path)
    else:
        logger.info("文件为需解析文件调用文件解析工具")
        filepath = tool_file_parse(path)
        if Path(filepath).suffix in FileType:
           return run(query,filepath)
        logger.error("文件录入失败，请检查文件格式")
        raise ValueError("文件录入失败，请检查文件格式")




if __name__=="__main__":
    p="这个人的简历怎么样"
    a = get_rag_results(p,"个人简历.pdf")
    print(a)
