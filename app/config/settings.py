from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    MODEL_API_KEY: str
    MODEL_NAME: str
    EMBEDDING_MODEL_NAME: str
    POSTGRESQL_CNS: str
    DEFAULT_USER_ID: str = "default"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf8",
        extra="ignore",
    )


settings = Settings()
