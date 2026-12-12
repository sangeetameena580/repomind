"""
features/arch_analyzer.py — v3
--------------------------------
Public API consumed by streamlit_app.py:

  generate_repo_gist(repo_path)      → RepoGist
  generate_arch_report(repo_path)    → (str, GraphData)
  build_graph_data(repo_path)        → GraphData
  build_dependency_graph(repo_path)  → nx.DiGraph
  explain_file(file_path, repo_path) → str
  detect_layer(filepath)             → str
  get_quick_questions(repo_path)     → list[str]
  LAYER_COLORS, LAYER_LABELS         → dict constants
"""
from __future__ import annotations
import re
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
from typing import NamedTuple

import networkx as nx
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from config import GROQ_API_KEY, LLM_MODEL, MAX_TOKENS

# ── Constants ──────────────────────────────────────────────────────────────────

LAYER_COLORS: dict[str, str] = {
    "control":    "#ff6b6b",
    "service":    "#45b7d1",
    "repository": "#4ecdc4",
    "utils":      "#feca57",
}

LAYER_LABELS: dict[str, str] = {
    "control":    "🔴 Control",
    "service":    "🔵 Service",
    "repository": "🟢 Repository",
    "utils":      "🟡 Utils",
}

SKIP_DIRS = {"__pycache__", ".venv", "venv", "node_modules", ".git", "dist", "build"}
CODE_EXTS = {".py", ".java", ".js", ".ts", ".jsx", ".tsx", ".go", ".rb"}

FUNC_PATTERNS = {
    ".py":  r"^\s*(?:def|async def)\s+\w+",
    ".java": r"^\s*(?:public|protected|private)?\s*(?:static\s+)?[\w<>\[\], ?]+\s+\w+\s*\(",
    ".js":  r"^\s*(?:export\s+)?(?:async\s+)?function\s+\w+|"
            r"^\s*(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\(?.*\)?\s*=>",
    ".jsx": r"^\s*(?:export\s+)?(?:async\s+)?function\s+\w+|"
            r"^\s*(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\(?.*\)?\s*=>",
    ".ts":  r"^\s*(?:export\s+)?(?:async\s+)?function\s+\w+|"
            r"^\s*(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\(?.*\)?\s*=>",
    ".tsx": r"^\s*(?:export\s+)?(?:async\s+)?function\s+\w+|"
            r"^\s*(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\(?.*\)?\s*=>",
    ".go":  r"^\s*func\s+\w+",
    ".rb":  r"^\s*def\s+\w+",
}


# ── Data models ────────────────────────────────────────────────────────────────

class GraphData(NamedTuple):
    nodes:     list[dict]
    edges:     list[dict]
    top_files: list[tuple[str, float]]


@dataclass
class RepoGist:
    name:         str
    description:  str
    stack:        list
    stats:        dict
    entry_points: list
    top_files:    list
    layers:       dict


# ── Layer detection ────────────────────────────────────────────────────────────

def detect_layer(filepath: str) -> str:
    name = filepath.lower()
    if any(x in name for x in ["route", "controller", "handler", "endpoint",
                                "app.py", "main.py", "cli.py", "api/", "view"]):
        return "control"
    if any(x in name for x in ["service", "manager", "processor", "orchestrat",
                                "search.py", "agent", "pipeline"]):
        return "service"
    if any(x in name for x in ["repository", "repo", "db/", "database",
                                "vectorstore", "embedder", "retriever", "store",
                                "chroma", "faiss", "loader"]):
        return "repository"
    return "utils"


# ── Import graph ───────────────────────────────────────────────────────────────

def _extract_python_imports(source: str, repo_root: Path) -> list:
    local = []
    for m in re.finditer(r"^(?:from|import)\s+([\w.]+)", source, re.MULTILINE):
        mod = m.group(1).replace(".", "/")
        for c in [repo_root / f"{mod}.py", repo_root / mod / "__init__.py"]:
            if c.exists():
                local.append(str(c.relative_to(repo_root)))
    return local


def _extract_java_package_and_imports(source: str) -> tuple[str, list[str]]:
    package = ""
    imports: list[str] = []
    for line in source.splitlines():
        line = line.strip()
        if line.startswith("package "):
            package = line.replace("package", "", 1).strip().rstrip(";")
        elif line.startswith("import "):
            imp = line.replace("import", "", 1).strip().rstrip(";")
            if not imp.startswith(("java.", "javax.")):
                imports.append(imp)
    return package, imports


def build_dependency_graph(repo_path: Path) -> nx.DiGraph:
    G = nx.DiGraph()
    # ── Python imports ───────────────────────────────────────────────────
    for fpath in repo_path.rglob("*.py"):
        if any(p.name in SKIP_DIRS for p in fpath.parents):
            continue
        rel = str(fpath.relative_to(repo_path))
        G.add_node(rel)
        try:
            for imp in _extract_python_imports(fpath.read_text(errors="replace"), repo_path):
                if imp != rel:
                    G.add_edge(rel, imp)
        except Exception:
            pass

    # ── Java imports ─────────────────────────────────────────────────────
    java_files = [
        f for f in repo_path.rglob("*.java")
        if not any(p.name in SKIP_DIRS for p in f.parents)
    ]
    java_fqn_to_rel: dict[str, str] = {}
    java_pkg_to_rels: dict[str, list[str]] = defaultdict(list)

    for fpath in java_files:
        rel = str(fpath.relative_to(repo_path))
        G.add_node(rel)
        try:
            src = fpath.read_text(errors="replace")
        except Exception:
            continue
        pkg, _ = _extract_java_package_and_imports(src)
        fqn = f"{pkg}.{fpath.stem}" if pkg else fpath.stem
        java_fqn_to_rel[fqn] = rel
        if pkg:
            java_pkg_to_rels.setdefault(pkg, []).append(rel)

    for fpath in java_files:
        rel = str(fpath.relative_to(repo_path))
        try:
            src = fpath.read_text(errors="replace")
        except Exception:
            continue
        _, imports = _extract_java_package_and_imports(src)
        for imp in imports:
            if imp.endswith(".*"):
                pkg = imp[:-2]
                for tgt in java_pkg_to_rels.get(pkg, []):
                    if tgt != rel:
                        G.add_edge(rel, tgt)
            else:
                tgt = java_fqn_to_rel.get(imp)
                if tgt and tgt != rel:
                    G.add_edge(rel, tgt)
    return G


def build_graph_data(repo_path: Path, max_nodes: int = 40) -> GraphData:
    G = build_dependency_graph(repo_path)
    if G.number_of_nodes() == 0:
        return GraphData([], [], [])
    in_deg = dict(G.in_degree())
    try:
        pagerank    = nx.pagerank(G, alpha=0.85, max_iter=200)
        betweenness = nx.betweenness_centrality(G)
    except Exception:
        pagerank    = {n: 1.0 for n in G.nodes}
        betweenness = {n: 0.0 for n in G.nodes}
    top = sorted(G.nodes, key=lambda x: pagerank.get(x, 0), reverse=True)[:max_nodes]
    nodes = [{
        "id": f, "label": Path(f).name,
        "color":   LAYER_COLORS.get(detect_layer(f), "#7a8b9e"),
        "size":    max(12, min(55, int(12 + pagerank.get(f, 0) * 800))),
        "in_deg":  in_deg.get(f, 0),
        "pagerank": round(pagerank.get(f, 0), 4),
        "between":  round(betweenness.get(f, 0), 4),
        "layer":    detect_layer(f),
        "folder":   Path(f).parts[0] if len(Path(f).parts) > 1 else "root",
    } for f in top]
    edges      = [{"source": u, "target": v} for u, v in G.subgraph(set(top)).edges()]
    top_scored = [(f, float(in_deg[f])) for f in
                  sorted(top, key=lambda x: in_deg.get(x, 0), reverse=True)[:15]]
    return GraphData(nodes, edges, top_scored)


# ── Repo Gist ──────────────────────────────────────────────────────────────────

def _detect_stack(repo_path: Path) -> list:
    stack = []
    req = repo_path / "requirements.txt"
    if req.exists():
        txt = req.read_text(errors="replace").lower()
        for key, label in [
            ("fastapi", "FastAPI"), ("flask", "Flask"), ("django", "Django"),
            ("streamlit", "Streamlit"), ("langchain", "LangChain"),
            ("openai", "OpenAI"), ("groq", "Groq"), ("chromadb", "ChromaDB"),
            ("faiss", "FAISS"), ("sqlalchemy", "SQLAlchemy"), ("redis", "Redis"),
            ("pydantic", "Pydantic"), ("sentence", "SentenceTransformers"),
            ("transformers", "HuggingFace"), ("torch", "PyTorch"),
            ("langgraph", "LangGraph"), ("tree_sitter", "tree-sitter"),
        ]:
            if key in txt:
                stack.append(label)
    # Java build files
    for build in ["pom.xml", "build.gradle", "build.gradle.kts"]:
        bp = repo_path / build
        if not bp.exists():
            continue
        btxt = bp.read_text(errors="replace").lower()
        if "spring-boot" in btxt:
            stack.append("Spring Boot")
        if "quarkus" in btxt:
            stack.append("Quarkus")
        if "micronaut" in btxt:
            stack.append("Micronaut")
    exts = {f.suffix for f in repo_path.rglob("*") if f.is_file()}
    if ".py"  in exts: stack.append("Python")
    if ".js"  in exts or ".jsx" in exts: stack.append("JavaScript")
    if ".ts" in exts or ".tsx" in exts: stack.append("TypeScript")
    if ".java" in exts: stack.append("Java")
    if ".go"   in exts: stack.append("Go")
    if ".rb"   in exts: stack.append("Ruby")
    return stack[:8]


def _count_functions_for_ext(ext: str, src: str) -> int:
    pat = FUNC_PATTERNS.get(ext)
    if not pat:
        return 0
    try:
        return len(re.findall(pat, src, re.MULTILINE))
    except Exception:
        return 0


def _count_stats(repo_path: Path) -> dict:
    code_files = total_lines = functions = 0
    for f in repo_path.rglob("*"):
        if not f.is_file() or f.suffix not in CODE_EXTS:
            continue
        if any(p.name in SKIP_DIRS for p in f.parents):
            continue
        code_files += 1
        try:
            src = f.read_text(errors="replace")
            total_lines += len(src.splitlines())
            functions   += _count_functions_for_ext(f.suffix, src)
        except Exception:
            pass
    return {
        "py_files": code_files,
        "code_files": code_files,
        "total_lines": total_lines,
        "functions": functions,
    }


def _get_entry_points(repo_path: Path) -> list:
    found: list[str] = []

    py_primary = {"main.py", "__main__.py"}
    py_secondary = {"app.py", "cli.py", "start.py", "run.py", "server.py"}
    js_primary = {"main.js", "index.js"}
    js_secondary = {"app.js", "server.js"}
    ts_primary = {"main.ts", "index.ts"}
    ts_secondary = {"app.ts", "server.ts"}
    go_names   = {"main.go"}
    java_names = {"Main.java", "Application.java"}
    test_dirs  = {"test", "tests", "spec", "__tests__"}

    def _add(fp: Path) -> None:
        if any(p.name in test_dirs for p in fp.parents):
            return
        rel = str(fp.relative_to(repo_path))
        if rel not in found:
            found.append(rel)

    # Name-based heuristics (primary only)
    for f in repo_path.rglob("*"):
        if not f.is_file():
            continue
        if any(p.name in SKIP_DIRS for p in f.parents):
            continue
        if any(p.name in test_dirs for p in f.parents):
            continue
        if f.suffix == ".py" and f.name in py_primary:
            _add(f)
        elif f.suffix in {".js", ".jsx"} and f.name in js_primary:
            _add(f)
        elif f.suffix in {".ts", ".tsx"} and f.name in ts_primary:
            _add(f)
        elif f.suffix == ".go" and f.name in go_names:
            _add(f)
        elif f.suffix == ".java" and f.name in java_names:
            _add(f)
        if len(found) >= 5:
            return found[:5]

    # Java main method / Spring Boot
    if not any(p.endswith(".java") for p in found):
        for f in repo_path.rglob("*.java"):
            if any(p.name in SKIP_DIRS for p in f.parents):
                continue
            if any(p.name in test_dirs for p in f.parents):
                continue
            try:
                src = f.read_text(errors="replace")
            except Exception:
                continue
            if "@SpringBootApplication" in src or "public static void main" in src:
                _add(f)
                if len(found) >= 5:
                    return found[:5]

    # Secondary name-based heuristics (only if no primary entry points found)
    if not found:
        for f in repo_path.rglob("*"):
            if not f.is_file():
                continue
            if any(p.name in SKIP_DIRS for p in f.parents):
                continue
            if any(p.name in test_dirs for p in f.parents):
                continue
            if f.suffix == ".py" and f.name in py_secondary:
                _add(f)
            elif f.suffix in {".js", ".jsx"} and f.name in js_secondary:
                _add(f)
            elif f.suffix in {".ts", ".tsx"} and f.name in ts_secondary:
                _add(f)
            if len(found) >= 5:
                return found[:5]

    # Fallback: first few code files at root
    if not found:
        for f in repo_path.iterdir():
            if f.is_file() and f.suffix in CODE_EXTS:
                if not any(p.name in test_dirs for p in f.parents):
                    _add(f)
                if len(found) >= 3:
                    break

    return found[:5]


_GIST_SYS = """\
You are a senior engineer writing a 2-sentence codebase summary for a new developer.
Sentence 1: what the project DOES (user-facing purpose, be concrete).
Sentence 2: the KEY technical approach (real tech names used).
No padding. Max 55 words total."""


def generate_repo_gist(repo_path: Path) -> RepoGist:
    stats        = _count_stats(repo_path)
    stack        = _detect_stack(repo_path)
    entry_points = _get_entry_points(repo_path)
    G            = build_dependency_graph(repo_path)
    in_deg       = dict(G.in_degree())
    top          = sorted(in_deg, key=in_deg.get, reverse=True)[:5]

    layer_counts: dict = defaultdict(int)
    for f in repo_path.rglob("*"):
        if not f.is_file() or f.suffix not in CODE_EXTS:
            continue
        if not any(p.name in SKIP_DIRS for p in f.parents):
            layer_counts[detect_layer(str(f.relative_to(repo_path)))] += 1

    readme = ""
    for rn in ["README.md", "README.rst", "README.txt", "readme.md"]:
        rp = repo_path / rn
        if rp.exists():
            readme = rp.read_text(errors="replace")[:600]
            break

    prompt = (
        f"Repo: {repo_path.name}\nStack: {', '.join(stack) or 'General'}\n"
        f"Size: {stats['py_files']} code files, {stats['total_lines']:,} lines, "
        f"{stats['functions']} functions\n"
        f"Entry: {', '.join(entry_points) or 'none'}\n"
        f"Core files: {', '.join(top) or 'none'}\n"
        f"README: {readme[:400] or 'none'}\n\nWrite the 2-sentence summary now."
    )
    try:
        llm  = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=0.3, max_tokens=120)
        desc = llm.invoke([SystemMessage(content=_GIST_SYS), HumanMessage(content=prompt)]).content.strip()
    except Exception:
        desc = f"A codebase with {stats['py_files']} files and {stats['functions']} functions."

    return RepoGist(
        name=repo_path.name, description=desc, stack=stack,
        stats=stats, entry_points=entry_points, top_files=top,
        layers=dict(layer_counts),
    )


# ── File explainer ─────────────────────────────────────────────────────────────

_FILE_SYS = """\
Senior engineer explaining ONE file to a new team member. Max 200 words.
EXACTLY these headers:

## Purpose
One sentence.

## Key Definitions
3-5 most important functions/classes, one line each.

## Connections
What it imports and what imports it (real filenames).

## Watch Out
One gotcha, or "Nothing unusual."
"""


def explain_file(file_path: str, repo_path: Path) -> str:
    full = repo_path / file_path
    if not full.exists():
        hits = list(repo_path.rglob(Path(file_path).name))
        if hits:
            full      = hits[0]
            file_path = str(full.relative_to(repo_path))
        else:
            return f"❌ File not found: `{file_path}`"
    try:
        src = full.read_text(errors="replace")[:5000]
    except Exception as e:
        return f"❌ Could not read: {e}"
    llm = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=0.2, max_tokens=500)
    return llm.invoke([
        SystemMessage(content=_FILE_SYS),
        HumanMessage(content=f"File: `{file_path}`\n\n```python\n{src}\n```"),
    ]).content


# ── Architecture onboarding guide ──────────────────────────────────────────────

_ARCH_SYS = """\
Senior engineer writing a concise onboarding guide. EXACTLY these sections:

## Entry Points
Real filenames where execution starts.

## Layer Architecture
Layers present, folders mapped to each layer, one line each.

## Data Flow
One complete operation end-to-end: real filenames and → arrows.

## Core Modules
One sentence per top-level folder.

## Read These First
5 files, numbered, one sentence each explaining WHY.

Real filenames only. Max 350 words.
"""


def generate_arch_report(repo_path: Path) -> tuple:
    gd  = build_graph_data(repo_path)
    G   = build_dependency_graph(repo_path)
    fc: dict = defaultdict(int)
    for n in G.nodes:
        fc[Path(n).parts[0] if len(Path(n).parts) > 1 else "root"] += 1

    prompt = (
        f"Repo: `{repo_path.name}`\n"
        f"Files: {G.number_of_nodes()} | Edges: {G.number_of_edges()}\n\n"
        f"Folders:\n" + "\n".join(f"  {k}/: {v}" for k, v in sorted(fc.items())) +
        f"\n\nMost-imported:\n" + "\n".join(f"  - `{f}` ({int(s)} imports)" for f, s in gd.top_files) +
        f"\n\nSample imports:\n" + "\n".join(f"  {u} → {v}" for u, v in list(G.edges)[:30])
    )
    llm = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=0.3, max_tokens=MAX_TOKENS)
    return llm.invoke([SystemMessage(content=_ARCH_SYS), HumanMessage(content=prompt)]).content, gd


# ── Quick questions ────────────────────────────────────────────────────────────

def get_quick_questions(repo_path: Path) -> list:
    G      = build_dependency_graph(repo_path)
    in_deg = dict(G.in_degree())
    qs = [
        "Explain the overall architecture",
        "What are the main entry points?",
        "Walk me through the data flow",
        "What are the most critical files?",
        "Find potential security issues",
    ]
    for f in sorted(in_deg, key=in_deg.get, reverse=True)[:3]:
        stem = Path(f).stem
        if stem not in ("__init__", "config", "settings"):
            qs.append(f"What does {stem} do?")
            break
    return qs[:6]
