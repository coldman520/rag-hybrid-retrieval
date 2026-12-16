from pydantic_settings import BaseSettings

from pathlib import Path

from pydantic import ValidationError
ENV_PATH = Path(__file__).resolve().parent
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class LLMconfig(BaseSettings):
    deepseek_api_key:str
    model:str = "deepseek-v4-flash"
    temperature:float = 0
    base_url:str="https://api.deepseek.com"
    max_retries:int = 5     #总共最多尝试五次
    retry_base_seconds:float = 1.0
    retry_max_seconds:float = 30.0
    model_config ={"env_file":ENV_PATH/".env"}
try:
    llmfig = LLMconfig()
except ValidationError as e:
    print(f"配置加载失败:{e}")
    raise SystemExit(1)



class Settings(BaseSettings):
    deepseek_api_key:str
    embedding_model:str = "BAAI/bge-large-zh-v1.5"
    k:int = 5
    chunk_size:int = 200
    chunk_overlap:int = 20
try:
    settings = LLMconfig()
except ValidationError as e:
    print(f"配置加载失败:{e}")
    raise SystemExit(1)


class Path(BaseSettings):
    FAISS_DIR = _PROJECT_ROOT / "faiss_index"
    DOC_DIR = _PROJECT_ROOT/"doc"
    MANIFEST_DIR = _PROJECT_ROOT/FAISS_DIR/"manifest.json"
    model_config = {"arbitrary_types_allowed": True}
os_path = Path()
for doc in [os_path.FAISS_DIR,os_path.DOC_DIR,os_path.MANIFEST_DIR]:
    if not doc.exists():
        raise FileNotFoundError(f"路径不存在: {doc}")
