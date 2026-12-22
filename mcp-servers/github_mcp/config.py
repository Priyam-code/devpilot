"""Settings for the GitHub MCP server, read from environment variables.

Separate from the app's settings, so this server only ever needs one key.
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class GitHubSettings(BaseSettings):
    # Keeps the token out of the error if a setting is invalid.
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    # SecretStr shows as ********** if it is ever printed or logged.
    github_token: SecretStr = SecretStr("")
    github_api_url: str = "https://api.github.com"


def get_settings() -> GitHubSettings:
    return GitHubSettings()
