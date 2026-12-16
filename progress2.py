import os
import sys
import hashlib
import json
from pathlib import Path

import jieba
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers.bm25 import BM25Retriever
from pydantic_settings import BaseSettings
from pymilvus import MilvusClient

from .tool_file_utils import get_doc_path
from .tool_parse import tool_file_parse
from .logger import logger
from .logger import log_exception, log_time
from .openai.service import LLMService
from .config.Config import llmfig

try:
    import torch

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"


_PROJECT_ROOT = Path(__file__).resolve().parent
MILVUS_DIR = _PROJECT_ROOT / "milvus_index"
MILVUS_DB = MILVUS_DIR / "progress2.db"
DOC_DIR = _PROJECT_ROOT / "doc"
MANIFEST_PATH = MILVUS_DIR / "manifest.json"


class Settings(BaseSettings):
    deepseek_api_key: str
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    k: int = 5
    chunk_size: int = 200
    chunk_overlap: int = 20
    model_config = {"env_file": _PROJECT_ROOT / ".env"}


settings = Settings()

K = settings.k
CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap
SEPARATORS = ["\n\n", "\n", "。", " "]


class DocumentTracker:
    """文件追踪器——记录哪些文件已经被处理过。"""

    def __init__(self, manifest_path=MANIFEST_PATH):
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
        """写回 manifest，确保父目录存在。"""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2, ensure_ascii=False)

    def get_file_md5(self, file_path):
        """获取某个文件的 MD5。"""
        with open(file_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    def get_processed_md5(self, file_path):
        """获取某个文件在 manifest 里记录的 MD5。"""
        for entry in self.manifest["files"]:
            if entry["path"] == str(file_path):
                return entry["md5"]
        return None

    def get_processed_chunk_rule(self, file_path):
        """获取某个文件在 manifest 里记录的 chunk_rule。"""
        for entry in self.manifest["files"]:
            if entry["path"] == str(file_path):
                return entry.get("chunk_rule")
        return None

    def is_new_or_changed(self, file_path):
        """
        判断文件内容或切分规则是否变化。

        返回 (是否需要重建, 状态)。
        """
        current_md5 = self.get_file_md5(file_path)
        recorded_md5 = self.get_processed_md5(file_path)
        current_chunk_rule = get_text_splitter_data()
        recorded_chunk_rule = self.get_processed_chunk_rule(file_path)

        if recorded_md5 is None:
            return True, "new"
        if current_md5 != recorded_md5:
            return True, "changed"
        if current_chunk_rule == recorded_chunk_rule:
            return False, "unchanged"
        return True, "id_changed"

    def mark_processed(self, file_path):
        """记录文件已处理。"""
        current_md5 = self.get_file_md5(file_path)

        self.manifest["files"] = [
            entry
            for entry in self.manifest["files"]
            if entry["path"] != str(file_path)
        ]

        self.manifest["files"].append(
            {
                "path": str(file_path),
                "md5": current_md5,
                "chunk_rule": get_text_splitter_data(),
                "processed_at": str(Path(file_path).stat().st_mtime),
            }
        )
        self.save()


def zh_tokenizer(text: str) -> list[str]:
    return [word for word in jieba.cut(text) if word.strip()]


def get_text_splitter_data():
    return {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "separators": SEPARATORS,
    }


embeddings = HuggingFaceEmbeddings(
    model_name=settings.embedding_model,
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": True},
)


def _get_collection_name(path):
    """Milvus 集合名只使用安全字符，并按实际文件路径保持唯一。"""
    file_path = Path(get_doc_path(path)).resolve()
    digest = hashlib.md5(str(file_path).encode("utf-8")).hexdigest()
    return f"doc_{digest}"


def _open_milvus_client():
    MILVUS_DIR.mkdir(parents=True, exist_ok=True)
    return MilvusClient(uri=str(MILVUS_DB))


def _decode_metadata(value):
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        decoded = json.loads(value)
        return decoded if isinstance(decoded, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _row_to_document(row):
    metadata = _decode_metadata(row.get("metadata"))
    if row.get("chunk_index") is not None:
        metadata["chunk_index"] = row["chunk_index"]
    return Document(page_content=row.get("text", ""), metadata=metadata)


def _collection_exists(path):
    collection_name = _get_collection_name(path)
    client = _open_milvus_client()
    try:
        return client.has_collection(collection_name=collection_name)
    finally:
        client.close()


def build_vectorstore(path):
    """读取并切分文件，然后将向量和文本写入 Milvus Lite。"""
    loader = TextLoader(get_doc_path(path), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError(f"文件没有可写入向量库的内容: {path}")

    logger.info("首次运行建立 Milvus Lite 向量数据库")
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    collection_name = _get_collection_name(path)
    client = _open_milvus_client()

    try:
        if client.has_collection(collection_name=collection_name):
            client.drop_collection(collection_name=collection_name)

        client.create_collection(
            collection_name=collection_name,
            dimension=len(vectors[0]),
            metric_type="COSINE",
            auto_id=False,
            primary_field_name="id",
            vector_field_name="vector",
        )

        batch_size = 128
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vectors = vectors[start : start + batch_size]
            data = []

            for offset, (chunk, vector) in enumerate(
                zip(batch_chunks, batch_vectors)
            ):
                chunk_index = start + offset
                metadata = dict(chunk.metadata)
                metadata["chunk_index"] = chunk_index
                data.append(
                    {
                        "id": chunk_index,
                        "vector": vector,
                        "text": chunk.page_content,
                        "metadata": json.dumps(
                            metadata, ensure_ascii=False, default=str
                        ),
                        "chunk_index": chunk_index,
                    }
                )

            client.insert(collection_name=collection_name, data=data)

        client.flush(collection_name=collection_name)
        logger.info(
            f"Milvus Lite 向量数据库建立成功，共写入 {len(chunks)} 个文本块"
        )
    finally:
        client.close()


def _load_all_chunks(path):
    """从 Milvus 取回文本块，供 BM25 建立内存索引。"""
    collection_name = _get_collection_name(path)
    client = _open_milvus_client()
    try:
        rows = client.query(
            collection_name=collection_name,
            filter="id >= 0",
            output_fields=["id", "text", "metadata", "chunk_index"],
            limit=16384,
        )
    finally:
        client.close()

    if len(rows) == 16384:
        logger.warning("BM25 最多载入 16384 个文本块，当前集合可能已被截断")
    return [_row_to_document(row) for row in rows if row.get("text")]


def _milvus_similarity_search(query, path):
    collection_name = _get_collection_name(path)
    query_vector = embeddings.embed_query(query)
    client = _open_milvus_client()

    try:
        result = client.search(
            collection_name=collection_name,
            data=[query_vector],
            limit=K,
            output_fields=["text", "metadata", "chunk_index"],
            search_params={"metric_type": "COSINE", "params": {}},
        )
    finally:
        client.close()

    documents = []
    for hit in result[0] if result else []:
        entity = hit.get("entity") or {}
        document = _row_to_document(entity)
        if not document.page_content:
            continue
        if hit.get("distance") is not None:
            document.metadata["milvus_score"] = hit["distance"]
        documents.append(document)
    return documents


def _document_key(document):
    metadata = document.metadata
    source = str(metadata.get("source", ""))
    chunk_index = str(metadata.get("chunk_index", ""))
    text_digest = hashlib.md5(
        document.page_content.encode("utf-8")
    ).hexdigest()
    return f"{source}|{chunk_index}|{text_digest}"


def _weighted_reciprocal_rank(result_sets, weights, top_k):
    """按加权倒数排名融合 Milvus 和 BM25 的结果。"""
    scores = {}
    documents = {}
    rank_constant = 60

    for result_set, weight in zip(result_sets, weights):
        for rank, document in enumerate(result_set, start=1):
            key = _document_key(document)
            documents.setdefault(key, document)
            scores[key] = scores.get(key, 0.0) + weight / (
                rank_constant + rank
            )

    ordered_keys = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in ordered_keys[:top_k]]


def get_answer(query, path):
    talk = LLMService(llmfig)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "根据以下资料回答用户的问题，如果没有对应的资料千万不要瞎编{message}",
            ),
            ("user", "{query}"),
        ]
    )

    chunks = _load_all_chunks(path)

    vector_documents = _milvus_similarity_search(query, path)
    bm25_retriever = BM25Retriever.from_documents(
        chunks, preprocess_func=zh_tokenizer
    )
    bm25_retriever.k = K
    bm25_documents = bm25_retriever.invoke(query)

    message = _weighted_reciprocal_rank(
        [vector_documents, bm25_documents],
        weights=[0.5, 0.5],
        top_k=K,
    )
    results = talk.chat(
        query,
        context=message,
        prompt_system="根据以下资料回答用户的问题，如果没有对应的资料千万不要瞎编",
    )
    logger.info(f"执行语句花费 token：{results.usage_metadata}")
    return results.content


def run(query, path):
    file_path = get_doc_path(path)
    tracker = DocumentTracker(MANIFEST_PATH)
    needs_rebuild, status = tracker.is_new_or_changed(file_path)

    if not needs_rebuild and _collection_exists(path):
        logger.debug("规则文件已载入，直接从 Milvus Lite 向量数据库检索")
        return get_answer(query, path)

    logger.debug(
        f"规则文件已变化或 Milvus 集合不存在，执行 build_vectorstore: {status}"
    )
    build_vectorstore(path)
    tracker.mark_processed(file_path)
    return get_answer(query, path)


@log_time
@log_exception
def get_rag_results(query, path):
    file_types = [".txt", ".md", ".json", ".log"]
    if Path(path).suffix.lower() in file_types:
        logger.info("文件为文本文件，直接读取")
        return run(query, path)

    logger.info("文件为需解析文件，调用文件解析工具")
    filepath = tool_file_parse(path)
    if Path(filepath).suffix.lower() in file_types:
        return run(query, filepath)

    logger.error("文件录入失败，请检查文件格式")
    raise ValueError("文件录入失败，请检查文件格式")


if __name__ == "__main__":
    question = "这个人的简历怎么样"
    answer = get_rag_results(question, "个人简历.pdf")
    print(answer)

