"""The triage agent's four tools: three from the GitHub MCP server, plus search_code.

All of them are read-only and locked to one repo. The model never sees or picks
the repo, so text inside an issue can't send the agent to a different one.
"""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from mcp import Client, MCPError
from mcp.client.stdio import StdioServerParameters
from openai import OpenAIError

from app.config import get_settings
from app.llm import LLMError, safe_message
from app.retrieval.search import vector_search

# Only these are passed on, even if the server gets more tools later.
GITHUB_TOOLS = ("list_issues", "get_issue", "get_file")
GITHUB_TIMEOUT_SECONDS = 60

SEARCH_RESULTS = 5
MAX_CHUNK_CHARS = 1_200

SEARCH_CODE = {
    "name": "search_code",
    "description": (
        "Search the repo's Python code by meaning. Returns the best matching "
        "functions and classes, with their file and line numbers. It always "
        "searches the whole repo, and query is its only option."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What the code does, or the name of a function or class",
            }
        },
        "required": ["query"],
    },
}


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool = False
    # The agent asked for a search it already did.
    is_repeat: bool = False


class Toolbox:
    def __init__(self, client: Client, repo: str, repo_id: int):
        self.definitions: list[dict[str, Any]] = []
        # Files the agent read with get_file, and files its searches found.
        self.files_opened: set[str] = set()
        self.files_found: set[str] = set()
        self._searches: set[str] = set()
        self._client = client
        self._repo = repo
        self._repo_id = repo_id

    async def load(self) -> None:
        """Ask the MCP server for its tools, and describe them to the model."""
        tools = {tool.name: tool for tool in (await self._client.list_tools()).tools}
        functions = [
            {
                "name": name,
                "description": tools[name].description,
                "parameters": _without_repo(tools[name].input_schema),
            }
            for name in GITHUB_TOOLS
        ]
        self.definitions = [
            {"type": "function", "function": function}
            for function in [*functions, SEARCH_CODE]
        ]

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        """Run a tool. Problems come back as text, so the model can react to them."""
        functions = [definition["function"] for definition in self.definitions]
        options = {f["name"]: list(f["parameters"]["properties"]) for f in functions}
        if name not in options:
            return ToolResult(f"There is no tool called {name}", is_error=True)
        # The MCP server ignores unknown options. Then the model would think that,
        # for example, asking for only some lines had worked.
        if unknown := [option for option in args if option not in options[name]]:
            return ToolResult(
                f"{name} has no option called {', '.join(unknown)}. "
                f"It only has: {', '.join(options[name])}",
                is_error=True,
            )
        if name == "search_code":
            return await self._search_code(args)
        return await self._call_github(name, args)

    async def _call_github(self, name: str, args: dict[str, Any]) -> ToolResult:
        try:
            result = await self._client.call_tool(name, {**args, "repo": self._repo})
        except MCPError as exc:
            return ToolResult(f"{name} failed: {exc}", is_error=True)
        if result.is_error:
            text = "".join(getattr(part, "text", "") for part in result.content)
            text = text.removeprefix(f"Error executing tool {name}: ")
            return ToolResult(text, is_error=True)

        data = result.structured_content
        if name == "get_file":
            self.files_opened.add(data["path"])
            return ToolResult(f"{data['path']}\n{data['text']}")
        return ToolResult(json.dumps(data, ensure_ascii=False))

    async def _search_code(self, args: dict[str, Any]) -> ToolResult:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult("query must be some text to search for", is_error=True)
        search = query.strip().lower()
        if search in self._searches:
            return ToolResult(
                "You already did this search",
                is_error=True,
                is_repeat=True,
            )
        try:
            # In a thread, so the connection to the MCP server isn't held up.
            chunks = await asyncio.to_thread(
                vector_search, self._repo_id, query.strip(), SEARCH_RESULTS
            )
        except (OpenAIError, LLMError) as exc:
            return ToolResult(f"Search failed: {safe_message(exc)}", is_error=True)

        self._searches.add(search)
        self.files_found.update(chunk.file_path for chunk in chunks)
        blocks = [
            f"[{chunk.label}] {chunk.symbol_name}\n{cut(chunk.code, MAX_CHUNK_CHARS)}"
            for chunk in chunks
        ]
        return ToolResult("\n\n".join(blocks) or "No code found")


@asynccontextmanager
async def open_toolbox(repo: str, repo_id: int) -> AsyncIterator[Toolbox]:
    """Start the GitHub MCP server, and stop it again afterwards."""
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "github_mcp.server"],
        # The server gets the GitHub token and none of the other keys.
        env={
            "GITHUB_TOKEN": get_settings().github_token.get_secret_value(),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        },
    )
    error = None
    async with Client(server, read_timeout_seconds=GITHUB_TIMEOUT_SECONDS) as client:
        # An error leaving this block would come out wrapped in an
        # ExceptionGroup, which hides it from "except". So raise it afterwards.
        try:
            toolbox = Toolbox(client, repo, repo_id)
            await toolbox.load()
            yield toolbox
        except Exception as exc:
            error = exc
    if error:
        raise error


def cut(text: str, limit: int) -> str:
    """Shorten text to the limit, saying how much was left out."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[cut: {len(text) - limit:,} more characters]"


def _without_repo(schema: dict[str, Any]) -> dict[str, Any]:
    properties = {k: v for k, v in schema["properties"].items() if k != "repo"}
    required = [name for name in schema.get("required", []) if name != "repo"]
    return {**schema, "properties": properties, "required": required}
