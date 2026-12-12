"""
agents/call_graph.py
--------------------
AST-based function call graph for Python + Java files.

Builds a directed graph where:
  edge A → B means "function A calls function B"

Exposed as trace_call_graph() which the agent uses to answer:
  - "What does login() call?" (callees, depth N)
  - "What calls login()?" (callers, depth N)
  - "Full blast radius of changing login()?"
"""

from __future__ import annotations
import ast
from pathlib import Path
from collections import defaultdict
from typing import NamedTuple

import networkx as nx

# ── tree-sitter Java (optional) ───────────────────────────────────────────────
try:
    import tree_sitter_java as ts_java
    from tree_sitter import Language, Parser
    JAVA_TS_AVAILABLE = True
except Exception:
    JAVA_TS_AVAILABLE = False


# ── AST extraction ────────────────────────────────────────────────────────────

class FunctionDef(NamedTuple):
    name:  str
    file:  str   # relative path
    line:  int


def _extract_calls(source: str, filepath: str) -> list[tuple[str, str, int]]:
    """
    Parse Python source and return list of (caller_name, callee_name, line).
    Only tracks calls within function bodies.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    results = []

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.current_func = None

        def visit_FunctionDef(self, node):
            prev = self.current_func
            self.current_func = node.name
            self.generic_visit(node)
            self.current_func = prev

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            if self.current_func is None:
                self.generic_visit(node)
                return
            # Direct call: foo()
            if isinstance(node.func, ast.Name):
                results.append((self.current_func, node.func.id, node.lineno))
            # Method call: self.foo() or obj.foo()
            elif isinstance(node.func, ast.Attribute):
                results.append((self.current_func, node.func.attr, node.lineno))
            self.generic_visit(node)

    Visitor().visit(tree)
    return results


def _extract_java_calls(source: str, filepath: str) -> list[tuple[str, str, int]]:
    if not JAVA_TS_AVAILABLE:
        return []
    try:
        parser = Parser(Language(ts_java.language()))
        tree   = parser.parse(source.encode())
    except Exception:
        return []

    results: list[tuple[str, str, int]] = []

    def _name_of(node) -> str:
        name_node = node.child_by_field_name("name")
        if name_node and name_node.text:
            return name_node.text.decode()
        return ""

    def _collect_invocations(node, out: list[tuple[str, int]]):
        if node.type == "method_invocation":
            n = node.child_by_field_name("name")
            if n and n.text:
                out.append((n.text.decode(), node.start_point[0] + 1))
        for c in node.children:
            _collect_invocations(c, out)

    def _walk(node):
        if node.type in {"method_declaration", "constructor_declaration"}:
            caller = _name_of(node)
            if caller:
                inv = []
                _collect_invocations(node, inv)
                for callee, line in inv:
                    results.append((caller, callee, line))
        for c in node.children:
            _walk(c)

    _walk(tree.root_node)
    return results


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_call_graph(repo_path: Path) -> nx.DiGraph:
    """
    Walk all Python files and build a call graph.
    Node: function name (str)
    Edge: caller → callee, with attrs {file, line}
    """
    G = nx.DiGraph()
    skip = {"__pycache__", ".venv", "venv", "node_modules", ".git"}

    py_files = [
        f for f in repo_path.rglob("*.py")
        if not any(p.name in skip for p in f.parents)
    ]

    for fpath in py_files:
        rel = str(fpath.relative_to(repo_path))
        try:
            source = fpath.read_text(errors="replace")
        except Exception:
            continue

        for caller, callee, line in _extract_calls(source, rel):
            G.add_node(caller)
            G.add_node(callee)
            # Store all call sites as a list on the edge
            if G.has_edge(caller, callee):
                G[caller][callee]["sites"].append(f"{rel}:{line}")
            else:
                G.add_edge(caller, callee, sites=[f"{rel}:{line}"])

    # ── Java call graph ──────────────────────────────────────────────────
    java_files = [
        f for f in repo_path.rglob("*.java")
        if not any(p.name in skip for p in f.parents)
    ]

    for fpath in java_files:
        rel = str(fpath.relative_to(repo_path))
        try:
            source = fpath.read_text(errors="replace")
        except Exception:
            continue

        for caller, callee, line in _extract_java_calls(source, rel):
            G.add_node(caller)
            G.add_node(callee)
            if G.has_edge(caller, callee):
                G[caller][callee]["sites"].append(f"{rel}:{line}")
            else:
                G.add_edge(caller, callee, sites=[f"{rel}:{line}"])

    return G


# ── Tree formatter ─────────────────────────────────────────────────────────────

def _format_tree(
    G: nx.DiGraph,
    root: str,
    direction: str,   # "callees" or "callers"
    depth: int,
    max_depth: int,
    visited: set,
    prefix: str = "",
) -> list[str]:
    if depth > max_depth or root in visited:
        return []
    visited.add(root)

    lines = []
    neighbors = list(G.successors(root)) if direction == "callees" else list(G.predecessors(root))
    neighbors = [n for n in neighbors if n != root]  # skip self-calls

    for i, neighbor in enumerate(neighbors[:10]):   # cap at 10 per node
        is_last  = (i == len(neighbors) - 1) or (i == 9)
        branch   = "└── " if is_last else "├── "
        ext      = "    " if is_last else "│   "

        sites = G[root][neighbor]["sites"] if direction == "callees" else G[neighbor][root]["sites"]
        site  = sites[0] if sites else ""
        extra = f"  ← {site}" if site else ""

        lines.append(f"{prefix}{branch}`{neighbor}(){extra}`")
        lines.extend(_format_tree(
            G, neighbor, direction, depth + 1, max_depth,
            visited.copy(), prefix + ext
        ))

    return lines


# ── Public API ────────────────────────────────────────────────────────────────

def trace_function(
    repo_path: Path,
    function_name: str,
    max_depth: int = 3,
) -> str:
    """
    Trace a function in both directions:
      1. What does it call? (callees — the execution chain)
      2. What calls it?    (callers — the blast radius)

    Returns formatted markdown string.
    """
    G = build_call_graph(repo_path)

    if function_name not in G:
        # Try case-insensitive match
        matches = [n for n in G.nodes if n.lower() == function_name.lower()]
        if matches:
            function_name = matches[0]
        else:
            close = [n for n in G.nodes if function_name.lower() in n.lower()][:5]
            if close:
                return (
                    f"Function `{function_name}` not found in call graph.\n"
                    f"Similar names: {', '.join(f'`{c}`' for c in close)}"
                )
            return f"Function `{function_name}` not found in call graph."

    parts = [f"## Call Graph: `{function_name}()`\n"]

    # ── Callees (what it calls) ───────────────────────────────────────────────
    callee_lines = _format_tree(G, function_name, "callees", 0, max_depth, set())
    if callee_lines:
        parts.append(f"### 🔽 Calls (execution chain, depth {max_depth})")
        parts.append(f"`{function_name}()`")
        parts.extend(callee_lines)
    else:
        parts.append(f"### 🔽 Calls\n`{function_name}()` does not call any tracked functions.")

    parts.append("")

    # ── Callers (blast radius) ────────────────────────────────────────────────
    caller_lines = _format_tree(G, function_name, "callers", 0, max_depth, set())
    if caller_lines:
        parts.append(f"### 🔼 Called By (blast radius, depth {max_depth})")
        parts.append(f"`{function_name}()`")
        parts.extend(caller_lines)
    else:
        parts.append(f"### 🔼 Called By\nNo tracked callers found — `{function_name}()` may be an entry point.")

    # ── Stats ─────────────────────────────────────────────────────────────────
    n_callees = len(list(G.successors(function_name)))
    n_callers = len(list(G.predecessors(function_name)))
    parts.append(f"\n**Direct calls out:** {n_callees}  |  **Direct callers:** {n_callers}")

    return "\n".join(parts)
