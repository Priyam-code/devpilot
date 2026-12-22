"""Split Python files into chunks: one per function, class, method and module.

Tiny methods stay inside their class's chunk. The code is only parsed, never run.
"""

import ast
import copy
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

# Shorter methods say too little to be found by meaning, so they win searches
# they shouldn't. They are kept in their class's chunk instead.
MIN_METHOD_LINES = 5


@dataclass(frozen=True)
class Chunk:
    file_path: str
    symbol_name: str
    symbol_type: Literal["function", "class", "module"]
    # Line numbers start at 1 and include both ends.
    start_line: int
    end_line: int
    code: str
    # Describes the code in words. It's embedded with the code but not saved.
    header: str

    @property
    def embed_text(self) -> str:
        return f"{self.header}\n\n{self.code}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.embed_text.encode()).hexdigest()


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
        header = _header(file_path, kind, name, node)
        start, end = _first_line(node), node.end_lineno
        chunks.append(Chunk(file_path, name, kind, start, end, code, header))

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            add(node.name, node, _class_outline(node, lines))
            for item in node.body:
                if isinstance(item, FunctionNode) and not _stays_in_class(item):
                    add(f"{node.name}.{item.name}", item, _node_code(item, lines))
        elif isinstance(node, FunctionNode):
            add(node.name, node, _node_code(node, lines))
        else:
            module_lines.update(range(node.lineno, node.end_lineno + 1))

    if module_lines:
        numbers = sorted(module_lines)
        code = "\n".join(lines[number - 1] for number in numbers)
        header = _header(file_path, "module", Path(file_path).stem, tree)
        start, end = numbers[0], numbers[-1]
        chunks.insert(
            0, Chunk(file_path, MODULE_SYMBOL, "module", start, end, code, header)
        )
    return chunks


def _header(
    file_path: str, kind: str, name: str, node: SymbolNode | ast.Module
) -> str:
    """Describe a chunk in words, so a question can match more than its code."""
    header = [f"File: {file_path}", f"{kind.capitalize()}: {name}"]
    if "." in name:
        header.append(f"Class: {name.split('.')[0]}")
    if not isinstance(node, ast.Module):
        header.append(f"Signature: {_signature(node)}")
    if docstring := ast.get_docstring(node):
        # Only the first paragraph. The code already has the full docstring.
        first_paragraph = docstring.split("\n\n")[0]
        header.append(f"About: {' '.join(first_paragraph.split())}")
    return "\n".join(header)


def _signature(node: SymbolNode) -> str:
    """The "def" or "class" line, joined into one line if it was split."""
    bare = copy.copy(node)
    bare.decorator_list = []
    bare.body = [ast.Pass()]
    return ast.unparse(bare).strip().removesuffix("pass").rstrip().removesuffix(":")


def _stays_in_class(method: FunctionNode) -> bool:
    """True for tiny methods, and for @overload stubs, which contain no code."""
    if method.end_lineno - _first_line(method) + 1 < MIN_METHOD_LINES:
        return True
    names = [ast.unparse(decorator) for decorator in method.decorator_list]
    return any(name.split(".")[-1] == "overload" for name in names)


def _first_line(node: ast.AST) -> int:
    """The line a node starts on, counting any decorators above it."""
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(decorator.lineno for decorator in decorators)])


def _node_code(node: SymbolNode, lines: list[str]) -> str:
    return "\n".join(lines[_first_line(node) - 1 : node.end_lineno])


def _class_outline(node: ast.ClassDef, lines: list[str]) -> str:
    """The class's code, with "..." for the body of methods that have a chunk."""
    outline: list[str] = []
    next_line = _first_line(node)
    for item in node.body:
        if not isinstance(item, FunctionNode) or _stays_in_class(item):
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
