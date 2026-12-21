"""Split Python files into chunks: one per function, class, method and module.

The code is only parsed, never run.
"""

import ast
import hashlib
import logging
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
SymbolNode = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef

MODULE_SYMBOL = "<module>"


@dataclass(frozen=True)
class Chunk:
    file_path: str
    symbol_name: str
    symbol_type: Literal["function", "class", "module"]
    # Line numbers start at 1 and include both ends.
    start_line: int
    end_line: int
    code: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.code.encode()).hexdigest()


def chunk_file(path: Path, file_path: str) -> list[Chunk] | None:
    """Chunk the file at path, or log it and return None if it can't be parsed.

    file_path is the path to record, relative to the top of the repo.
    """
    try:
        # tokenize.open uses the encoding the file declares, or UTF-8.
        with tokenize.open(path) as file:
            return chunk_source(file.read(), file_path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        logger.warning("Skipped %s: %s: %s", file_path, type(exc).__name__, exc)
        return None


def chunk_source(source: str, file_path: str) -> list[Chunk]:
    """Split Python source into chunks. Raises SyntaxError if it doesn't parse."""
    tree = ast.parse(source)
    # Not splitlines(): it also splits on characters that ast doesn't count.
    lines = source.split("\n")
    chunks: list[Chunk] = []
    module_lines: set[int] = set()

    def add(name: str, node: SymbolNode, code: str) -> None:
        kind = "class" if isinstance(node, ast.ClassDef) else "function"
        chunks.append(
            Chunk(file_path, name, kind, _first_line(node), node.end_lineno, code)
        )

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            add(node.name, node, _class_outline(node, lines))
            for item in node.body:
                if isinstance(item, FunctionNode):
                    add(f"{node.name}.{item.name}", item, _node_code(item, lines))
        elif isinstance(node, FunctionNode):
            add(node.name, node, _node_code(node, lines))
        else:
            module_lines.update(range(node.lineno, node.end_lineno + 1))

    if module_lines:
        numbers = sorted(module_lines)
        code = "\n".join(lines[number - 1] for number in numbers)
        chunks.insert(
            0,
            Chunk(file_path, MODULE_SYMBOL, "module", numbers[0], numbers[-1], code),
        )
    return chunks


def _first_line(node: ast.AST) -> int:
    """The line a node starts on, counting any decorators above it."""
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(decorator.lineno for decorator in decorators)])


def _node_code(node: SymbolNode, lines: list[str]) -> str:
    return "\n".join(lines[_first_line(node) - 1 : node.end_lineno])


def _class_outline(node: ast.ClassDef, lines: list[str]) -> str:
    """The class's code with each method body replaced by "..."."""
    outline: list[str] = []
    next_line = _first_line(node)
    for item in node.body:
        if not isinstance(item, FunctionNode):
            continue
        first = item.body[0]
        body_start = _first_line(first)
        indent = lines[body_start - 1][: first.col_offset]
        if indent.strip():
            continue  # The body is on the "def" line, so keep the line whole.
        outline += lines[next_line - 1 : body_start - 1]
        outline.append(f"{indent}...")
        next_line = item.end_lineno + 1
    outline += lines[next_line - 1 : node.end_lineno]
    return "\n".join(outline)
