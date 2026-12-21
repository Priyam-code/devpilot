"""Application settings, read from environment variables.

Docker Compose loads .env into the container's environment. A missing variable
raises an error that names it, so nothing falls back to a hardcoded value.
"""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Without this, the error for a missing variable prints the other values,
    # including API keys.
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    # SecretStr shows as ********** if it is ever printed or logged.
    database_url: SecretStr

    groq_api_key: SecretStr
    groq_base_url: str
    chat_model: str

    gemini_api_key: SecretStr
    gemini_base_url: str
    embed_model: str


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them."""
    return Settings()
