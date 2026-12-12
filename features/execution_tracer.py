"""
features/execution_tracer.py  — v2
------------------------------------
Execution Path Tracer.

Fixes in v2:
  1. Filter builtins/stdlib — don't show print(), join(), zip(), len() etc.
  2. Fix code snippets — always find the function DEFINITION, not the call site
  3. Smarter walker — only follow functions actually defined in the repo
"""

from __future__ import annotations
import re
from pathlib import Path
from dataclasses import dataclass, field

from agents.call_graph import build_call_graph


# ── Call graph cache ──────────────────────────────────────────────────────────
_cg_cache: dict[str, object] = {}


def _get_call_graph(repo_path: Path):
    key = str(repo_path)
    if key not in _cg_cache:
        print(f"[tracer] Building call graph for {repo_path.name}…")
        _cg_cache[key] = build_call_graph(repo_path)
    return _cg_cache[key]


def invalidate_cg_cache(repo_path: Path) -> None:
    _cg_cache.pop(str(repo_path), None)


# ── Builtin / stdlib / noise filter ──────────────────────────────────────────
# FIX 1: These are never meaningful execution steps
BUILTIN_NOISE = {
    # Python builtins
    "print", "len", "range", "enumerate", "zip", "map", "filter",
    "sorted", "reversed", "list", "dict", "set", "tuple", "str", "int",
    "float", "bool", "type", "isinstance", "hasattr", "getattr", "setattr",
    "append", "extend", "update", "get", "pop", "keys", "values", "items",
    "join", "split", "strip", "replace", "format", "encode", "decode",
    "open", "read", "write", "close", "seek", "tell",
    "super", "next", "iter", "any", "all", "sum", "min", "max",
    # numpy/common lib noise
    "astype", "reshape", "tolist", "numpy", "array",
    # common noise
    "__init__", "__str__", "__repr__", "__len__", "__call__",
    "copy", "deepcopy", "update", "clear",
}


def _is_repo_function(G, fn: str, repo_path: Path) -> bool:
    """
    Only keep functions that are actually defined in the repo.
    Three-layer check:
      1. Block known builtins
      2. Block PascalCase names (third-party classes like RecursiveCharacterTextSplitter)
      3. Verify the function definition file exists in the repo
    """
    if fn in BUILTIN_NOISE:
        return False

    # Block PascalCase names — these are almost always imported third-party classes
    # e.g. RecursiveCharacterTextSplitter, ChromaDB, OpenAIEmbeddings
    if re.match(r'^[A-Z][a-zA-Z0-9]*$', fn):
        return False

    # Block snake_case names that look like they come from external libraries
    # by actually checking if a definition exists in the repo
    skip = {"__pycache__", ".venv", "venv", "node_modules", ".git", "dist", "build"}
    def_patterns = [
        re.compile(rf"(?:^|\s)def\s+{re.escape(fn)}\s*\("),
        re.compile(rf"(?:^|\s)async\s+def\s+{re.escape(fn)}\s*\("),
        re.compile(rf"(?:^|\s)function\s+{re.escape(fn)}\s*\("),
        re.compile(rf"(?:^|\s)const\s+{re.escape(fn)}\s*="),
        re.compile(rf"(?:public|private|protected).*\s+{re.escape(fn)}\s*\("),
        re.compile(rf"(?:^|\s)(?:public|private|protected|static|\s)*[\w<>\[\], ?]+\s+{re.escape(fn)}\s*\("),
    ]
    for fpath in repo_path.rglob("*"):
        if not fpath.is_file():
            continue
        if fpath.suffix not in {".py", ".js", ".ts", ".tsx", ".jsx", ".java"}:
            continue
        if any(p.name in skip for p in fpath.parents):
            continue
        try:
            src = fpath.read_text(errors="replace")
        except Exception:
            continue
        for pat in def_patterns:
            if pat.search(src):
                return True

    return False


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class PathStep:
    function: str
    file:     str
    line:     int
    code:     str
    depth:    int


@dataclass
class ExecutionPath:
    entry:      str
    resolved:   str
    steps:      list[PathStep] = field(default_factory=list)
    test_files: list[str]      = field(default_factory=list)
    error:      str            = ""


# ── FIX 2: Code snippet — always find the DEFINITION, never the call site ─────

def _find_function_definition(repo_path: Path, function_name: str) -> tuple[str, str, int]:
    """
    Grep the repo for where function_name is *defined* (not called).
    Returns (relative_file_path, code_snippet_15_lines, line_number).
    """
    skip = {"__pycache__", ".venv", "venv", "node_modules", ".git", "dist", "build"}

    # Patterns that match a function DEFINITION line
    def_patterns = [
        re.compile(rf"^\s*def\s+{re.escape(function_name)}\s*\("),           # Python
        re.compile(rf"^\s*async\s+def\s+{re.escape(function_name)}\s*\("),   # Python async
        re.compile(rf"^\s*function\s+{re.escape(function_name)}\s*\("),      # JS
        re.compile(rf"^\s*const\s+{re.escape(function_name)}\s*=\s*.*=>"),   # JS arrow
        re.compile(rf"^\s*(?:public|private|protected|static).*\s+{re.escape(function_name)}\s*\("),  # Java
        re.compile(rf"^\s*(?:public|private|protected|static|\s)*[\w<>\[\], ?]+\s+{re.escape(function_name)}\s*\("),  # Java (pkg-private)
    ]

    for fpath in repo_path.rglob("*"):
        if not fpath.is_file():
            continue
        if fpath.suffix not in {".py", ".js", ".ts", ".tsx", ".jsx", ".java"}:
            continue
        if any(p.name in skip for p in fpath.parents):
            continue
        try:
            lines = fpath.read_text(errors="replace").splitlines()
        except Exception:
            continue

        for i, line in enumerate(lines):
            for pat in def_patterns:
                if pat.search(line):
                    # Found the definition — grab 20 lines from here
                    snippet = "\n".join(lines[i: i + 20])
                    return str(fpath.relative_to(repo_path)), snippet, i + 1

    return "", f"# {function_name}() — definition not found in repo", 0


# ── Endpoint resolver ─────────────────────────────────────────────────────────

def _find_endpoint_handler(repo_path: Path, endpoint: str) -> str | None:
    ep = endpoint.strip().lstrip("/")
    patterns = [
        re.compile(r'@\w+\.(get|post|put|patch|delete|route)\s*\(\s*["\']/?'
                   + re.escape(ep) + r'["\']', re.IGNORECASE),
        re.compile(r'path\s*\(\s*["\']' + re.escape(ep) + r'/?["\']', re.IGNORECASE),
        re.compile(r'\.\s*(get|post|put|patch|delete)\s*\(\s*["\']/?'
                   + re.escape(ep) + r'["\']', re.IGNORECASE),
        re.compile(r'@\w*Mapping\s*\(\s*["\']/?'+ re.escape(ep) + r'["\']', re.IGNORECASE),
    ]
    skip    = {"__pycache__", ".venv", "venv", "node_modules", ".git"}
    src_ext = {".py", ".js", ".ts", ".tsx", ".jsx", ".java"}

    for fpath in repo_path.rglob("*"):
        if not fpath.is_file() or fpath.suffix not in src_ext:
            continue
        if any(p.name in skip for p in fpath.parents):
            continue
        try:
            lines = fpath.read_text(errors="replace").splitlines()
        except Exception:
            continue
        for i, line in enumerate(lines):
            for pat in patterns:
                if pat.search(line):
                    for j in range(i + 1, min(i + 5, len(lines))):
                        m = re.search(r"(?:def|async def|function|async function)\s+(\w+)", lines[j])
                        if m:
                            return m.group(1)
                        m2 = re.search(r"(?:public|private|protected).*\s+(\w+)\s*\(", lines[j])
                        if m2:
                            return m2.group(1)
    return None


# ── Test file detector ────────────────────────────────────────────────────────

def _find_tests_for(repo_path: Path, function_names: list[str]) -> list[str]:
    skip     = {"__pycache__", ".venv", "venv", "node_modules", ".git"}
    test_pat = re.compile(r"test", re.IGNORECASE)
    hits: set[str] = set()

    for fpath in repo_path.rglob("*"):
        if not fpath.is_file() or not test_pat.search(fpath.name):
            continue
        if any(p.name in skip for p in fpath.parents):
            continue
        try:
            content = fpath.read_text(errors="replace")
        except Exception:
            continue
        for fn in function_names:
            if fn in content:
                hits.add(str(fpath.relative_to(repo_path)))
                break
    return sorted(hits)[:8]


# ── FIX 3: Smarter path walker — repo-only functions ─────────────────────────

def _walk_path(
    G,
    repo_path: Path,
    start: str,
    max_depth: int = 4,
    max_width: int = 5,
) -> list[PathStep]:
    """
    BFS forward traversal.
    Only follows functions that are actually defined in this repo.
    Skips builtins, stdlib, and noise.
    """
    visited: set[str] = set()
    queue   = [(start, 0)]
    steps   = []

    while queue:
        fn, depth = queue.pop(0)
        if fn in visited or depth > max_depth:
            continue
        visited.add(fn)

        # FIX 2: Always get the definition, not the call site
        file_path, code, lineno = _find_function_definition(repo_path, fn)

        steps.append(PathStep(
            function = fn,
            file     = file_path,
            line     = lineno,
            code     = code,
            depth    = depth,
        ))

        if depth < max_depth:
            # FIX 1 + 3: Only follow real repo functions, skip builtins
            callees = [
                c for c in G.successors(fn)
                if c not in visited
                and c not in BUILTIN_NOISE
                and _is_repo_function(G, c, repo_path)
            ][:max_width]

            for callee in callees:
                queue.append((callee, depth + 1))

    return steps


# ── ASCII box diagram ─────────────────────────────────────────────────────────

def _render_ascii_box(path: ExecutionPath) -> str:
    lines_content = []

    entry_label = path.entry if path.entry.startswith("/") else f"→ {path.entry}"
    lines_content.append(entry_label)

    for step in path.steps:
        lines_content.append("  ↓")
        file_ref = f"{step.file}:{step.line}" if step.file and step.line else ""
        fn_label = f"{step.function}()"
        if file_ref:
            lines_content.append(f"{fn_label}   {file_ref}")
        else:
            lines_content.append(fn_label)

    width = max((len(l) for l in lines_content), default=40) + 4
    width = max(width, 45)

    top    = "┌" + "─" * (width - 2) + "┐"
    bottom = "└" + "─" * (width - 2) + "┘"

    box = [top]
    for l in lines_content:
        padding = width - 2 - len(l) - 1
        box.append(f"│ {l}{' ' * padding}│")
    box.append(bottom)

    return "\n".join(box)


# ── Public API ────────────────────────────────────────────────────────────────

def trace_execution_path(
    repo_path: Path,
    entry_point: str,
    max_depth: int = 4,
) -> ExecutionPath:
    ep_clean = re.sub(r"^(GET|POST|PUT|PATCH|DELETE)\s+", "", entry_point, flags=re.IGNORECASE).strip()
    G        = _get_call_graph(repo_path)
    resolved = None

    # Endpoint detection
    if ep_clean.startswith("/") or re.search(r"^(GET|POST|PUT|PATCH|DELETE)\s", entry_point, re.IGNORECASE):
        resolved = _find_endpoint_handler(repo_path, ep_clean)

    # Direct function name
    if not resolved:
        if entry_point in G:
            resolved = entry_point
        else:
            matches  = [n for n in G.nodes if n.lower() == entry_point.lower()]
            resolved = matches[0] if matches else None

    if not resolved:
        fuzzy = [n for n in G.nodes
                 if entry_point.lower() in n.lower()
                 and n not in BUILTIN_NOISE][:5]
        hint  = f" Did you mean: {', '.join(fuzzy)}?" if fuzzy else ""
        return ExecutionPath(
            entry=entry_point, resolved="",
            error=f"Could not resolve `{entry_point}` to a function in this repo.{hint}",
        )

    steps      = _walk_path(G, repo_path, resolved, max_depth=max_depth)
    test_files = _find_tests_for(repo_path, [s.function for s in steps])

    return ExecutionPath(
        entry=entry_point, resolved=resolved,
        steps=steps, test_files=test_files,
    )


def format_execution_path(path: ExecutionPath) -> str:
    if path.error:
        return f"❌ {path.error}"

    parts = [f"## Execution Path: `{path.entry}`\n"]
    parts.append("```")
    parts.append(_render_ascii_box(path))
    parts.append("```\n")
    parts.append("### Step-by-Step\n")

    for i, step in enumerate(path.steps, 1):
        ref  = f"`{step.file}:{step.line}`" if step.file else ""
        lang = "python"
        if step.file.endswith(".java"):                        lang = "java"
        elif step.file.endswith((".js", ".ts", ".jsx", ".tsx")): lang = "javascript"
        parts.append(f"**{i}. `{step.function}()`** {ref}")
        if step.code.strip():
            parts.append(f"```{lang}\n{step.code[:400]}\n```")
        parts.append("")

    files = list({s.file for s in path.steps if s.file})
    if files:
        parts.append(f"**Files involved:** {', '.join(f'`{f}`' for f in files)}\n")

    if path.test_files:
        parts.append(f"**Test coverage:** {', '.join(f'`{t}`' for t in path.test_files)}\n")
    else:
        parts.append("**Test coverage:** ⚠️ No test files found for this path\n")

    return "\n".join(parts)
