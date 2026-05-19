"""应用配置管理,通过环境变量加载。"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    minimax_api_key: str = ""
    minimax_model: str = "MiniMax-M2.7"
    base_url: str = ""

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/edu_agent"
    redis_url: str = "redis://localhost:6379/0"

    # Server
    api_port: int = 8000
    python_api_port: int = 8000
    java_api_port: int = 8080
    go_api_port: int = 8081
    frontend_port: int = 3000
    log_level: str = "INFO"

    model_config = {"env_file": "./.env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
