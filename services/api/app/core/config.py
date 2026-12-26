from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General App Settings
    APP_NAME: str = "ShopMate API"
    ENVIRONMENT: str = "development"
    DATABASE_URL: str = "postgresql+asyncpg://localhost/shopmate"

    # ChatterMate.ai Configuration
    CHATTERMATE_BASE_URL: str = Field(
        default="https://api.chattermate.ai",
        description="Base URL for ChatterMate API",
    )
    CHATTERMATE_CHAT_PATH: str = Field(
        default="/v1/chat/completions",
        description="Chat endpoint path",
    )
    CHATTERMATE_AUTH_HEADER: str = Field(
        default="Authorization",
        description="Header key used for authentication",
    )
    CHATTERMATE_AUTH_PREFIX: str = Field(
        default="Bearer ",
        description="Prefix preceding the API key in the auth header",
    )
    CHATTERMATE_API_KEY: str = Field(
        default="",
        description="Server-side ChatterMate API key (never expose to client)",
    )
    CHATTERMATE_TIMEOUT_S: float = Field(
        default=30.0,
        description="Request timeout in seconds",
    )


settings = Settings()
