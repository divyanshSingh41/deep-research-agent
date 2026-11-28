from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str
    groq_api_key: str | None = None
    openrouter_api_key: str | None = None

    ollama_base_url: str = "http://localhost:11434/v1"

    email_smtp_server: str | None = None
    email_smtp_port: int = 587
    email_address: str | None = None
    email_password: str | None = None
    tavily_api_key: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()