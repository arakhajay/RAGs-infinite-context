from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    APP_NAME: str = "RLM RAG System"
    API_V1_STR: str = "/api/v1"
    
    # Model Providers
    OPENAI_API_KEY: Optional[str] = None
    DEEPSEEK_API_KEY: Optional[str] = None
    PERPLEXITY_API_KEY: Optional[str] = None
    HUGGINGFACE_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    
    # Model Specs
    LLM_MODEL_MASTER: str = "deepseek-chat"
    
    # Vector DB
    VECTOR_STORE_PATH: str = "data/vector_store"
    CONTEXT_WINDOW_SIZE: int = 8192
    SUMMARY_THRESHOLD: float = 0.9
    
    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
