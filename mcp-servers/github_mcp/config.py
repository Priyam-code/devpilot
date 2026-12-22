"""Settings for the GitHub MCP servers, read from environment variables.

Separate from the app's settings, and split in two, so each server only ever loads
the one token it needs.
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class GitHubSettings(BaseSettings):
    # Keeps the token out of the error if a setting is invalid.
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    # SecretStr shows as ********** if it is ever printed or logged.
    github_token: SecretStr = SecretStr("")
    github_api_url: str = "https://api.github.com"


class GitHubWriteSettings(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    github_write_token: SecretStr = SecretStr("")
    github_api_url: str = "https://api.github.com"
    # Repos that may be written to, as owner/name with commas in between. Empty
    # means none.
    write_allowed_repos: str = ""

    @property
    def allowed_repos(self) -> set[str]:
        """The allowed repos in lower case, because GitHub ignores capitals."""
        names = [name.strip().lower() for name in self.write_allowed_repos.split(",")]
        return {name for name in names if name}


def get_settings() -> GitHubSettings:
    return GitHubSettings()


def get_write_settings() -> GitHubWriteSettings:
    return GitHubWriteSettings()
