from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str = ""
    model_name: str = "gemini-3.5-flash-lite"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rrf_k: int = 60

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
