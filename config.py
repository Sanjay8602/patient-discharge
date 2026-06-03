import os
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # LLM Configuration
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    
    # Model selections
    MODEL_PROVIDER: str = os.getenv("MODEL_PROVIDER", "mock")  # choices: "mock", "gemini", "openai", "ollama"
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")
    
    # Agent constraints
    MAX_STEPS: int = int(os.getenv("MAX_STEPS", "10"))  # Hard iteration cap
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.0"))
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
