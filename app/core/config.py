from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    app_env: str = 'dev'
    app_name: str = 'enterprise-rag-support'
    host: str = '0.0.0.0'
    port: int = 8000

    qdrant_url: str = 'http://localhost:6333'
    qdrant_collection: str = 'techqa_support_docs'

    embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2'
    rerank_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'

    openai_api_key: str | None = None
    openai_model: str = 'gpt-4.1-mini'

    top_k_dense: int = 12
    top_k_bm25: int = 12
    top_k_final: int = 6


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
