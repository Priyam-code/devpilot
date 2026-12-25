"""Application settings, read from environment variables.

Docker Compose loads .env into the container's environment. A missing key, URL or
model name raises an error that names it. Only settings with a default below can
be left out.
"""

import os
import string
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    BeforeValidator,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# The length of every vector. The database columns have the same size.
EMBED_DIMENSIONS = 768

# Spaces, line breaks, and characters that show nothing at all
INVISIBLE = string.whitespace + "\u00a0\u200b\ufeff"


class Settings(BaseSettings):
    # Without this, the error for a missing variable prints the other values,
    # including API keys.
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    # "demo" is for a server that strangers can reach. See demo.py.
    deploy_mode: Literal["local", "demo"] = "local"
    # Visitors must send this with every request that can cost something.
    demo_api_key: SecretStr = SecretStr("")
    # Requests for each visitor in an hour, and model calls for all of them in 24.
    demo_hourly_requests: int = Field(default=10, ge=1)
    demo_daily_calls: int = Field(default=30, ge=1)
    # The header with the visitor's address, if a host puts a proxy in front of the
    # app. It must be one that visitors can't fake.
    visitor_ip_header: str = ""

    # SecretStr shows as ********** if it is ever printed or logged.
    database_url: SecretStr

    groq_api_key: SecretStr
    groq_base_url: str
    chat_model: str
    # A smaller model for the deep agent's helpers. The lead uses chat_model.
    subagent_model: str = "openai/gpt-oss-20b"
    # The model for /ask. If it's empty, /ask uses chat_model too.
    ask_model: str = ""

    gemini_api_key: SecretStr
    gemini_base_url: str
    embed_model: str

    # Only the triage agent needs this, so the rest of the app works without it.
    github_token: SecretStr = SecretStr("")

    # Only the approval queue uses these. See github_mcp/write.py for the checks.
    github_write_token: SecretStr = SecretStr("")
    write_allowed_repos: str = ""

    # Tracing is off unless all three are set. See tracing.py.
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    # Langfuse's own guides use both names.
    langfuse_base_url: str = Field(
        default="", validation_alias=AliasChoices("langfuse_base_url", "langfuse_host")
    )

    # The free limits for 24 hours, for each Groq model. See usage.py.
    groq_daily_calls: int = Field(default=100, ge=1)
    groq_daily_tokens: int = Field(default=200_000, ge=1)
    # Empty means unknown. Then there is no percentage and no warning.
    gemini_daily_calls: Annotated[
        Annotated[int, Field(ge=1)] | None,
        BeforeValidator(lambda value: value or None),
    ] = None

    # Where tests run. "sandbox" is the service name in docker-compose.yml.
    sandbox_url: str = "http://sandbox:9000"

    # How /ask finds code, and how many chunks it sends to the chat model.
    search_method: Literal["vector", "hybrid"] = "vector"
    top_k: int = Field(default=10, ge=1, le=50)

    @field_validator("*", mode="before")
    @classmethod
    def clean(cls, value: object) -> object:
        """Drop what is easily pasted along with a value on a host's website.

        A key with an empty line behind it looks right there, but never matches.
        """
        if not isinstance(value, str):
            return value
        value = value.strip(INVISIBLE)
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1].strip(INVISIBLE)
        return value

    @model_validator(mode="after")
    def fill_in_ask_model(self) -> "Settings":
        self.ask_model = self.ask_model or self.chat_model
        return self

    @model_validator(mode="after")
    def lock_down_demo_mode(self) -> "Settings":
        if self.deploy_mode == "demo":
            if not self.demo_api_key.get_secret_value():
                raise ValueError("DEMO_API_KEY must be set when DEPLOY_MODE is demo")
            self.github_write_token = SecretStr("")
            self.write_allowed_repos = ""
            # So that no program started by the app gets it either.
            os.environ.pop("GITHUB_WRITE_TOKEN", None)
        return self


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them."""
    return Settings()
