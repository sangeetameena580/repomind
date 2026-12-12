"""
ingestion/ast_parser.py
-----------------------
Parses source files with tree-sitter to extract function/class-level chunks.
Falls back to line-based splitting for unsupported languages.

Key insight: chunking at the AST node boundary (not character count) means
every chunk is a *complete, meaningful unit of code* — no half-functions.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

# ── tree-sitter imports (graceful fallback if bindings missing) ───────────────
try:
    import tree_sitter_python     as ts_python
    import tree_sitter_javascript as ts_javascript
    from tree_sitter import Language, Parser
    TS_AVAILABLE = True
except ImportError:
    TS_AVAILABLE = False

try:
    import tree_sitter_java as ts_java  # type: ignore[import]
    JAVA_AVAILABLE = True
except ImportError:
    JAVA_AVAILABLE = False

from config import MAX_CHUNK_LINES, MAX_FILE_SIZE_KB, CODE_EXTENSIONS


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class CodeChunk:
    """One semantically meaningful chunk of code ready to be embedded."""
    content:    str                        # the actual code text
    file_path:  str                        # relative path inside the repo
    language:   str                        # "python", "javascript", …
    chunk_type: str                        # "function", "class", "module", "lines"
    name:       str                        # symbol name (or "" for plain blocks)
    start_line: int
    end_line:   int
    metadata:   dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"{self.file_path}:{self.start_line}-{self.end_line}"


# ── Language → tree-sitter Language object ───────────────────────────────────

def _build_languages() -> dict[str, "Language"]:
    if not TS_AVAILABLE:
        return {}
    langs: dict[str, Language] = {}
    try:
        langs["python"]     = Language(ts_python.language())
    except Exception:
        pass
    try:
        langs["javascript"] = Language(ts_javascript.language())
        langs["typescript"] = Language(ts_javascript.language())   # close enough
    except Exception:
        pass
    try:
        if JAVA_AVAILABLE:
            langs["java"] = Language(ts_java.language())
    except Exception:
        pass
    return langs

_LANGUAGES: dict[str, "Language"] = {}   # lazy-init


def _get_languages() -> dict[str, "Language"]:
    global _LANGUAGES
    if not _LANGUAGES:
        _LANGUAGES = _build_languages()
    return _LANGUAGES


# ── Extension → language name ─────────────────────────────────────────────────

EXT_TO_LANG: dict[str, str] = {
    ".py":   "python",
    ".js":   "javascript",
    ".jsx":  "javascript",
    ".ts":   "typescript",
    ".tsx":  "typescript",
    ".java": "java",
}


# ── Core parsing ─────────────────────────────────────────────────────────────

def _extract_ast_chunks(source: str, language: str, rel_path: str) -> list[CodeChunk]:
    """Use tree-sitter to extract function + class definitions."""
    langs = _get_languages()
    if language not in langs:
        return []

    parser = Parser(langs[language])
    tree   = parser.parse(source.encode())
    lines  = source.splitlines()
    chunks: list[CodeChunk] = []

    # node types we want to capture
    TARGET_TYPES = {
        "python":     {"function_definition", "class_definition"},
        "javascript": {"function_declaration", "function_expression",
                       "arrow_function", "class_declaration",
                       "method_definition"},
        "typescript": {"function_declaration", "function_expression",
                       "arrow_function", "class_declaration",
                       "method_definition"},
        "java":       {"method_declaration", "constructor_declaration",
                       "class_declaration", "interface_declaration",
                       "enum_declaration"},
    }
    targets = TARGET_TYPES.get(language, set())

    def _name_of(node) -> str:
        """Try to pull the symbol name out of an AST node."""
        for child in node.children:
            if child.type in ("identifier", "property_identifier"):
                return child.text.decode() if child.text else ""
        return ""

    def _walk(node):
        if node.type in targets:
            start = node.start_point[0]   # 0-indexed line
            end   = node.end_point[0]
            # skip huge blocks (probably generated code)
            if (end - start) <= MAX_CHUNK_LINES * 2:
                content = "\n".join(lines[start : end + 1])
                chunk_type = "function" if "function" in node.type or "method" in node.type else "class"
                chunks.append(CodeChunk(
                    content    = content,
                    file_path  = rel_path,
                    language   = language,
                    chunk_type = chunk_type,
                    name       = _name_of(node),
                    start_line = start + 1,   # convert to 1-indexed for citations
                    end_line   = end   + 1,
                ))
        for child in node.children:
            _walk(child)

    _walk(tree.root_node)
    return chunks


def _fallback_line_chunks(source: str, rel_path: str, language: str) -> list[CodeChunk]:
    """Split file into MAX_CHUNK_LINES blocks when tree-sitter isn't available."""
    lines  = source.splitlines()
    chunks = []
    for i in range(0, len(lines), MAX_CHUNK_LINES):
        block = lines[i : i + MAX_CHUNK_LINES]
        chunks.append(CodeChunk(
            content    = "\n".join(block),
            file_path  = rel_path,
            language   = language,
            chunk_type = "lines",
            name       = "",
            start_line = i + 1,
            end_line   = i + len(block),
        ))
    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

def parse_file(file_path: Path, repo_root: Path) -> list[CodeChunk]:
    """
    Parse a single file and return all chunks.
    Tries AST parsing first; falls back to line splitting.
    """
    rel_path = str(file_path.relative_to(repo_root))
    suffix   = file_path.suffix.lower()

    if suffix not in CODE_EXTENSIONS:
        return []

    # size guard
    if file_path.stat().st_size > MAX_FILE_SIZE_KB * 1024:
        return []

    try:
        source = file_path.read_text(errors="replace")
    except Exception:
        return []

    if not source.strip():
        return []

    language = EXT_TO_LANG.get(suffix, suffix.lstrip(".") or "text")

    # Try AST parse
    if TS_AVAILABLE and language in _get_languages():
        ast_chunks = _extract_ast_chunks(source, language, rel_path)
        if ast_chunks:
            # Add a "module-level" chunk for imports / top-level code
            chunks = [CodeChunk(
                content    = source[:3000],        # first ~3000 chars as module context
                file_path  = rel_path,
                language   = language,
                chunk_type = "module",
                name       = rel_path,
                start_line = 1,
                end_line   = min(len(source.splitlines()), 80),
            )] + ast_chunks
            return chunks

    # Fallback
    return _fallback_line_chunks(source, rel_path, language)