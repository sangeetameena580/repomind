"""
agents/tools.py
---------------
Five LangChain tools the LangGraph agent can call.

Each tool receives the current repo_path via closure (set by build_tools()).
This avoids global state — the agent is instantiated fresh per repo session.
"""

from __future__ import annotations
from pathlib import Path

from langchain_core.tools import tool


def build_tools(repo_path: Path) -> list:
    """
    Return the five agent tools pre-bound to a specific repo.
    Call this once after a repo is indexed.
    """

    # ── 1. semantic + keyword search ─────────────────────────────────────────
    @tool
    def search_code(query: str) -> str:
        """
        Search the codebase semantically AND by keywords.
        Use this to find relevant functions, classes, or logic.
        Returns file citations with the matching code.

        Args:
            query: Natural-language description of what you're looking for.
        """
        from rag.retriever import hybrid_search
        hits = hybrid_search(repo_path, query, top_k=4)
        if not hits:
            return "No relevant code found for that query."
        parts = []
        for h in hits:
            meta = h["metadata"]
            parts.append(
                f"📄 {meta['citation']}  [{meta.get('chunk_type','')} {meta.get('name','')}]\n"
                f"```{meta.get('language','')}\n{h['content'][:600]}\n```"
            )
        return "\n\n---\n\n".join(parts)

    # ── 2. read a specific file ───────────────────────────────────────────────
    @tool
    def read_file(relative_path: str) -> str:
        """
        Read the full contents of a file in the repository.
        Use this when you need to examine a specific file completely.

        Args:
            relative_path: Path relative to the repo root, e.g. "fastapi/routing.py"
        """
        target = repo_path / relative_path
        if not target.exists():
            # Try case-insensitive search
            candidates = list(repo_path.rglob(Path(relative_path).name))
            if candidates:
                target = candidates[0]
            else:
                return f"File not found: {relative_path}"
        try:
            content = target.read_text(errors="replace")
            # Limit to 8000 chars to avoid token overflow
            if len(content) > 3000:
                content = content[:3000] + "\n… [truncated — file is large]"
            return f"**{relative_path}**\n```\n{content}\n```"
        except Exception as e:
            return f"Error reading file: {e}"

    # ── 3. grep for exact string ──────────────────────────────────────────────
    @tool
    def grep_codebase(pattern: str) -> str:
        """
        Search for an exact string or identifier across all files.
        Useful when you know the name of a function, class, or variable.

        Args:
            pattern: Exact string to search for (case-sensitive).
        """
        matches = []
        for fpath in repo_path.rglob("*"):
            if not fpath.is_file():
                continue
            if fpath.suffix.lower() not in {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java"}:
                continue
            try:
                lines = fpath.read_text(errors="replace").splitlines()
            except Exception:
                continue
            rel = str(fpath.relative_to(repo_path))
            for i, line in enumerate(lines, 1):
                if pattern in line:
                    matches.append(f"{rel}:{i}:  {line.strip()}")
            if len(matches) > 20:
                matches.append("… [truncated]")
                break
        if not matches:
            return f"Pattern {pattern!r} not found in the codebase."
        return "\n".join(matches)

    # ── 4. find callers of a function ─────────────────────────────────────────
    @tool
    def find_callers(function_name: str) -> str:
        """
        Find every place in the codebase that calls a given function.
        Useful for understanding how a function is used.

        Args:
            function_name: Name of the function (just the name, no parentheses).
        """
        return grep_codebase.invoke(f"{function_name}(")

    # ── 5. list files in the repo ─────────────────────────────────────────────
    @tool
    def list_files(directory: str = "") -> str:
        """
        List all files in the repository (or a subdirectory).
        Use this to understand project structure.

        Args:
            directory: Subdirectory to list, e.g. "src/api". Empty = list root.
        """
        base = repo_path / directory if directory else repo_path
        if not base.exists():
            return f"Directory not found: {directory}"

        skip = {"__pycache__", "node_modules", ".git", ".venv", "venv"}
        lines = []
        for fpath in sorted(base.rglob("*")):
            if any(p.name in skip for p in fpath.parents):
                continue
            rel = str(fpath.relative_to(repo_path))
            if fpath.is_dir():
                lines.append(f"📁 {rel}/")
            else:
                lines.append(f"   {rel}")
            if len(lines) > 200:
                lines.append("… [truncated]")
                break
        return "\n".join(lines) if lines else "Empty directory."

    # ── 6. full call graph trace ──────────────────────────────────────────────
    @tool
    def trace_call_graph(function_name: str) -> str:
        """
        Trace the full call graph of a function in both directions.
        Shows: what this function calls (execution chain) AND what calls it (blast radius).
        Use this for deep impact analysis, understanding execution flow, or blast radius.

        Args:
            function_name: Name of the function to trace (just the name, no parentheses).
        """
        from agents.call_graph import trace_function
        return trace_function(repo_path, function_name, max_depth=3)

    # ── 7. execution path tracer ──────────────────────────────────────────────
    @tool
    def trace_execution_path(entry_point: str) -> str:
        """
        Trace the full execution path from a function name or HTTP endpoint.
        Shows every function called, in order, with file references and test coverage.
        Use this when asked: "what happens when X is called", "trace /endpoint", "execution flow of Y".

        Args:
            entry_point: Function name (e.g. 'authenticate') OR endpoint (e.g. '/login', 'POST /login')
        """
        from features.execution_tracer import trace_execution_path as _trace, format_execution_path
        path = _trace(repo_path, entry_point, max_depth=4)
        return format_execution_path(path)

    return [search_code, read_file, grep_codebase, find_callers, list_files, trace_call_graph, trace_execution_path]
