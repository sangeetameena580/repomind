"""
ui/streamlit_app.py — RepoMind v10  (Python 3.11 safe — no backslash in f-strings)
Tabs: 💬 chat  |  🗺 explorer  |  🔍 pr review
"""
import sys, json, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import streamlit.components.v1 as _components
from langchain_core.messages import HumanMessage, AIMessage

from ingestion.repo_cloner  import clone_or_update
from ingestion.embedder     import collection_exists, embed_and_store
from ingestion.chunker      import chunk_repo
from ingestion.reindexer    import incremental_reindex, mark_fully_indexed
from agents.graph           import build_agent, run_agent, stream_agent
from features.pr_reviewer   import review_pr
from features.arch_analyzer import (
    generate_repo_gist, generate_arch_report,
    explain_file, detect_layer, get_quick_questions,
    LAYER_COLORS, LAYER_LABELS, build_dependency_graph,
)
from features.execution_tracer import trace_execution_path, _render_ascii_box

st.set_page_config(
    page_title="RepoMind", page_icon="⬡",
    layout="wide", initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@300;400;500;600;700&family=Fira+Code:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family:'Manrope',sans-serif; background:#0d1117; color:#e2e8f0; }
code, pre, [data-testid="stCode"] * { font-family:'Fira Code',monospace !important; }

[data-testid="stSidebar"] { background:#090c10 !important; border-right:1px solid #1a2332 !important; }
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label { color:#64748b !important; font-size:.75rem !important; }

.main .block-container { padding-top:1.5rem; max-width:1440px; }

.rm-wordmark { font-size:1.1rem; font-weight:700; color:#e2e8f0; letter-spacing:-.02em; }
.rm-wordmark span { color:#7ba0d0; }
.rm-sub { font-family:'Fira Code',monospace; font-size:.55rem; color:#1e2a3e; letter-spacing:.08em; margin-top:.2rem; }

[data-testid="stTabs"] > div:first-child { border-bottom:1px solid #1a2332; }
button[data-baseweb="tab"] {
    font-family:'Manrope',sans-serif !important; font-size:.73rem !important;
    letter-spacing:.06em !important; text-transform:uppercase !important;
    color:#64748b !important; padding:.5rem 1rem !important;
    border-bottom:2px solid transparent !important; background:transparent !important;
    transition:all .2s !important; font-weight:500 !important;
}
button[data-baseweb="tab"][aria-selected="true"] { color:#7ba0d0 !important; border-bottom:2px solid #7ba0d0 !important; }
button[data-baseweb="tab"]:hover { color:#94b8da !important; }

.msg-user { background:#0f1825; border:1px solid #1e2a3e; border-left:3px solid #5b8fc7;
    border-radius:5px; padding:.85rem 1rem; margin:.5rem 0; font-size:.86rem; line-height:1.75; }
.msg-ai { background:#090c10; border:1px solid #1a2332; border-left:3px solid #7ba0d0;
    border-radius:5px; padding:.85rem 1rem; margin:.5rem 0; font-size:.86rem; line-height:1.75; }
.msg-role { font-family:'Fira Code',monospace; font-size:.57rem; letter-spacing:.12em;
    text-transform:uppercase; margin-bottom:.28rem; display:block; color:#7ba0d0; font-weight:600; }

@keyframes spin   { from{transform:rotate(0)} to{transform:rotate(360deg)} }
@keyframes fadein { from{opacity:0;transform:translateY(4px)} to{opacity:1;transform:translateY(0)} }

.tool-badge { display:inline-flex; align-items:center; gap:7px;
    font-family:'Fira Code',monospace; font-size:.65rem; color:#7ba0d0;
    background:#0f1825; border:1px solid #1e2a3e; border-radius:4px;
    padding:5px 10px; margin:4px 0; animation:fadein .2s ease; }
.tool-spin { display:inline-block; width:9px; height:9px; animation:spin 1s linear infinite; }

.empty-state { text-align:center; padding:3rem 2rem; border:1px solid #1a2332;
    border-radius:8px; margin:1.5rem 0; background:#090c10; }
.empty-state h2 { font-size:.92rem; color:#7ba0d0; margin-bottom:.35rem; font-weight:600; }
.empty-state p  { font-size:.76rem; color:#64748b; line-height:1.9; }

.stButton > button[kind="primary"] {
    background:#0f1825 !important; border:1px solid #4a7ab5 !important;
    color:#7ba0d0 !important; font-family:'Manrope',sans-serif !important;
    font-size:.68rem !important; letter-spacing:.05em !important; text-transform:uppercase !important;
    border-radius:5px !important; transition:all .2s !important; font-weight:600 !important; }
.stButton > button[kind="primary"]:hover {
    background:#0f2030 !important; border-color:#7ba0d0 !important; color:#a8c8e8 !important; }
.stButton > button[kind="secondary"] {
    background:transparent !important; border:1px solid #1e2a3e !important;
    color:#64748b !important; font-size:.66rem !important;
    border-radius:5px !important; transition:all .2s !important; }
.stButton > button[kind="secondary"]:hover { border-color:#4a7ab5 !important; color:#7ba0d0 !important; }

.stTextInput input, .stTextArea textarea {
    background:#0d1117 !important; border:1px solid #1a2332 !important;
    border-radius:5px !important; color:#e2e8f0 !important;
    font-family:'Fira Code',monospace !important; font-size:.77rem !important; }
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color:#4a7ab5 !important; box-shadow:0 0 0 2px rgba(74,122,181,.12) !important; }
[data-testid="stChatInput"] textarea {
    background:#0d1117 !important; border:1px solid #1a2332 !important;
    color:#e2e8f0 !important; font-family:'Fira Code',monospace !important;
    font-size:.77rem !important; border-radius:5px !important; }

.sec { font-size:.59rem; letter-spacing:.14em; text-transform:uppercase; color:#2a3a4e;
    border-bottom:1px solid #1a2332; padding-bottom:.25rem;
    margin-bottom:.65rem; margin-top:1rem; font-weight:600; }

.gist-card { background:linear-gradient(135deg,#0d1520 0%,#0a0f1a 100%);
    border:1px solid #1e2a3e; border-radius:10px;
    padding:1.2rem 1.5rem; margin-bottom:1rem; animation:fadein .4s ease; }
.gist-name { font-size:1.1rem; font-weight:700; color:#e2e8f0; margin-bottom:.25rem; }
.gist-desc { font-size:.84rem; color:#94a3b8; line-height:1.85; margin-bottom:.8rem; }
.gist-stat { display:inline-block; font-family:'Fira Code',monospace; font-size:.63rem;
    color:#7ba0d0; background:#0f1825; border:1px solid #1e2a3e;
    border-radius:3px; padding:2px 7px; margin:2px; }
.badge { display:inline-block; font-family:'Fira Code',monospace; font-size:.6rem;
    font-weight:600; padding:2px 7px; border-radius:3px; margin:2px; }
.repo-pill { display:inline-block; font-family:'Fira Code',monospace; font-size:.65rem;
    color:#7ba0d0; background:#0f1825; border:1px solid #1e2a3e;
    border-radius:3px; padding:2px 7px; }
.exec-box { background:#090c10; border:1px solid #1e2a3e; border-radius:6px;
    padding:.9rem 1.2rem; font-family:'Fira Code',monospace; font-size:.74rem;
    color:#7ba0d0; line-height:1.9; white-space:pre; overflow-x:auto; }
[data-testid="stExpander"] { background:#0d1117 !important; border:1px solid #1a2332 !important; border-radius:5px !important; }
hr { border-color:#1a2332 !important; }
::-webkit-scrollbar { width:4px; height:4px; }
::-webkit-scrollbar-track { background:#0d1117; }
::-webkit-scrollbar-thumb { background:#1a2332; border-radius:2px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for _k, _v in {
    "repo_path": None, "agent": None, "chat_history": [],
    "indexed_url": "", "repo_agents": {}, "gist": None,
    "exp_file": None, "exp_explain": None,
    "exp_trace": None, "exp_trace_key": "",
    "arch_chat": [],
    "overview_content": None, "overview_repo": None,
    "arch_mode": "chat",  # "chat" | "explore"
    "arch_chat": [],      # separate history for architect tab
    "pr_history": [], "pr_show": None, "pr_show_url": None,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _get_indexed_repos():
    from config import REPOS_DIR
    repos = []
    if REPOS_DIR.exists():
        for d in sorted(REPOS_DIR.iterdir()):
            if d.is_dir() and collection_exists(d):
                repos.append({"name": d.name, "path": d})
    return repos


def _switch_repo(repo_path: Path, url: str):
    name = repo_path.name
    if name in st.session_state.repo_agents:
        agent = st.session_state.repo_agents[name]["agent"]
    else:
        agent = build_agent(repo_path)
        st.session_state.repo_agents[name] = {"path": repo_path, "url": url, "agent": agent}
    st.session_state.update({
        "repo_path": repo_path, "agent": agent, "indexed_url": url,
        "chat_history": [], "gist": None,
        "exp_file": None, "exp_explain": None, "exp_trace": None,
        "pr_history": [], "pr_show": None, "pr_show_url": None,
    })


def _render_message(content: str, role: str = "ai"):
    css   = "msg-user" if role == "user" else "msg-ai"
    label = "you"      if role == "user" else "repomind"
    st.markdown(
        '<div class="' + css + '"><span class="msg-role">' + label + '</span>' + content + '</div>',
        unsafe_allow_html=True,
    )
    if role != "ai" or not st.session_state.repo_path:
        return
    pat  = re.compile(r"`{0,3}([a-zA-Z0-9_/\\.-]+\.[a-zA-Z]{1,6}):(\d+)(?:-(\d+))?`{0,3}")
    seen: set = set()
    for m in pat.finditer(content):
        fp = m.group(1)
        ls = int(m.group(2))
        le = int(m.group(3)) if m.group(3) else ls
        key = fp + ":" + str(ls)
        if key in seen:
            continue
        seen.add(key)
        cand = st.session_state.repo_path / fp
        if not cand.exists():
            hits = list(st.session_state.repo_path.rglob(Path(fp).name))
            cand = hits[0] if hits else None
        if not cand:
            continue
        label_exp = "// " + fp + ":" + str(ls) + ("-" + str(le) if le != ls else "")
        with st.expander(label_exp):
            try:
                lines = cand.read_text(errors="replace").splitlines()
                s = max(0, ls - 3)
                e = min(len(lines), le + 3)
                st.code("\n".join(lines[s:e]),
                        language=cand.suffix.lstrip(".") or "text",
                        line_numbers=True)
                st.caption("`" + str(cand.relative_to(st.session_state.repo_path)) + "` · " + str(s+1) + "–" + str(e))
            except Exception as ex:
                st.caption("could not read: " + str(ex))


def _gist_html(gist) -> str:
    stack_bits = "".join('<span class="gist-stat">' + s + "</span>" for s in gist.stack)
    if not stack_bits:
        stack_bits = '<span class="gist-stat">General</span>'
    code_files = gist.stats.get("code_files", gist.stats.get("py_files", 0))
    stat_bits = (
        '<span class="gist-stat">📄 ' + str(code_files) + " files</span>"
        + '<span class="gist-stat">⚡ ' + str(gist.stats.get("functions", 0)) + " fn</span>"
        + '<span class="gist-stat">📏 ' + format(gist.stats.get("total_lines", 0), ",") + " lines</span>"
    )
    ep_bits = " · ".join(
        '<code style="font-size:.64rem;color:#7ba0d0">' + e + "</code>"
        for e in gist.entry_points[:3]
    ) or '<em style="color:#2a3a4e">none detected</em>'
    layer_bits = ""
    for ly, cnt in gist.layers.items():
        if cnt == 0:
            continue
        c = LAYER_COLORS.get(ly, "#7a8b9e")
        lb = LAYER_LABELS.get(ly, ly)
        layer_bits += (
            '<span class="badge" style="background:' + c + '18;color:' + c
            + ';border:1px solid ' + c + '44">' + lb + " " + str(cnt) + "</span>"
        )
    return (
        '<div class="gist-card">'
        '<div class="gist-name">📦 ' + gist.name + "</div>"
        '<div class="gist-desc">' + gist.description + "</div>"
        '<div style="margin-bottom:.65rem">' + stat_bits + "</div>"
        '<div style="margin-bottom:.5rem">' + stack_bits + "</div>"
        '<div style="margin-bottom:.45rem;font-size:.67rem;color:#2a3a4e">entry → ' + ep_bits + "</div>"
        "<div>" + layer_bits + "</div>"
        "</div>"
    )


def _build_folder_structure(repo_path: Path, max_depth: int = 2) -> list:
    """
    Returns VS Code-style tree rows with proper
    ├── └── │  connectors, color-coded, with inline notes from folder_notes dict.
    Call once, pass folder_notes separately when rendering.
    Returns list of dicts: {prefix, name, is_dir, key, fc}
    """
    SKIP = {"__pycache__", ".venv", "venv", "node_modules", ".git",
            "dist", "build", ".idea", ".mypy_cache", ".pytest_cache"}
    CODE_EXTS = {".py", ".java", ".js", ".ts", ".jsx", ".tsx", ".go", ".rb"}
    FILE_EXTS = {".py", ".java", ".md", ".txt", ".toml", ".yaml",
                 ".yml", ".json", ".env", ".cfg", ".ini",
                 ".sh", ".js", ".ts", ".jsx", ".tsx"}

    rows = []

    def _list_entries(parent: Path) -> list[Path]:
        entries = sorted(parent.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        return [e for e in entries if not e.name.startswith(".") and e.name not in SKIP]

    def _collapse_dir(start: Path) -> tuple[Path, str]:
        parts = [start.name]
        cur = start
        while True:
            kids = _list_entries(cur)
            dirs = [k for k in kids if k.is_dir()]
            files = [k for k in kids if k.is_file()]
            if files or len(dirs) != 1:
                break
            cur = dirs[0]
            parts.append(cur.name)
            if len(parts) > 8:
                break
        return cur, "/".join(parts) + "/"

    def _add_entries(parent: Path, depth: int):
        entries = _list_entries(parent)
        for idx, entry in enumerate(entries):
            is_last = (idx == len(entries) - 1)
            connector = "" if depth == 0 else ("└── " if is_last else "├── ")
            if entry.is_dir():
                end_dir, disp = _collapse_dir(entry)
                code_fc = len([
                    f for f in end_dir.rglob("*")
                    if f.suffix in CODE_EXTS
                    and not any(p.name in SKIP for p in f.parents)
                ])
                rows.append({
                    "depth": depth, "connector": connector,
                    "name": disp, "key": end_dir.name,
                    "is_dir": True, "fc": code_fc, "is_last": is_last,
                })
                if depth < max_depth:
                    _add_entries(end_dir, depth + 1)
                    if len(rows) > 60:
                        return
            else:
                if entry.suffix in FILE_EXTS:
                    rows.append({
                        "depth": depth, "connector": connector,
                        "name": entry.name, "key": entry.name,
                        "is_dir": False, "fc": 0, "is_last": is_last,
                    })
            if len(rows) > 60:
                return

    _add_entries(repo_path, 0)
    return rows


def _generate_overview_llm(gist, repo_path: Path) -> dict:
    """
    Single LLM call that returns a dict with:
      what_is_it, how_it_works, prerequisites, use_cases, folder_notes
    All in simple, beginner-friendly language.
    """
    from langchain_groq import ChatGroq
    from langchain_core.messages import SystemMessage, HumanMessage
    from config import GROQ_API_KEY, LLM_MODEL

    # Build folder snapshot for context
    struct_rows = _build_folder_structure(repo_path, max_depth=2)
    struct_text = "\n".join(
        ("  " * r["depth"]) + r["name"]
        for r in struct_rows
    )

    # Collect top-level code file first-lines as mini-summaries
    file_hints = []
    SKIP = {"__pycache__", ".venv", "venv", "node_modules", ".git", "dist", "build"}
    CODE_EXTS = {".py", ".java", ".js", ".ts", ".jsx", ".tsx", ".go", ".rb"}
    for fp in sorted(repo_path.rglob("*")):
        if fp.suffix not in CODE_EXTS:
            continue
        if any(p.name in SKIP for p in fp.parents):
            continue
        if len(file_hints) >= 20:
            break
        try:
            lines = fp.read_text(errors="replace").splitlines()
            doc   = ""
            for ln in lines[:15]:
                stripped = ln.strip()
                if stripped.startswith(('"""', "'''", "//", "/*")):
                    doc = stripped.strip('"\' /*')[:120]
                    break
            if doc:
                rel = str(fp.relative_to(repo_path))
                file_hints.append(rel + ": " + doc)
        except Exception:
            pass

    readme_excerpt = ""
    for rn in ["README.md", "README.rst", "README.txt", "readme.md"]:
        rp2 = repo_path / rn
        if rp2.exists():
            readme_excerpt = rp2.read_text(errors="replace")[:800]
            break

    system = (
        "You are a friendly senior developer helping a complete beginner understand a codebase. "
        "Use plain English. No jargon without explanation. Be concrete and specific to THIS repo.\n\n"
        "Respond ONLY with valid JSON (no markdown fences) matching exactly this shape:\n"
        '{\n'
        '  "what_is_it": "2-3 sentences. What does this project DO for a user?",\n'
        '  "how_it_works": "3-5 sentences. The core technical loop — how data flows start to finish.",\n'
        '  "prerequisites": ["thing you need to know 1", "thing 2", "thing 3"],\n'
        '  "use_cases": ["use case 1", "use case 2", "use case 3"],\n'
        '  "folder_notes": {"folder_or_file": "one sentence what it does", ...}\n'
        "}"
    )

    user = (
        "Repo: " + gist.name + "\n"
        "Stack: " + ", ".join(gist.stack or ["General"]) + "\n"
        "Size: " + str(gist.stats.get("code_files", gist.stats.get("py_files", 0))) + " code files, "
        + str(gist.stats.get("functions", 0)) + " functions\n"
        "Entry points: " + ", ".join(gist.entry_points or ["none"]) + "\n\n"
        "Folder structure:\n" + struct_text + "\n\n"
        + ("File docstrings:\n" + "\n".join(file_hints) + "\n\n" if file_hints else "")
        + ("README excerpt:\n" + readme_excerpt + "\n\n" if readme_excerpt else "")
        + "Now write the JSON."
    )

    try:
        llm  = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=0.3, max_tokens=900)
        raw  = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content
        # strip possible markdown fences
        raw  = re.sub(r"^```[a-z]*\n?", "", raw.strip())
        raw  = re.sub(r"\n?```$", "", raw.strip())
        return json.loads(raw)
    except Exception:
        return _fallback_overview(gist)


def _fallback_overview(gist) -> dict:
    return {
        "what_is_it": gist.description,
        "how_it_works": "Could not generate description.",
        "prerequisites": ["Python 3.10+"],
        "use_cases": [],
        "folder_notes": {},
    }


def _flow_diagram_html(repo_path: Path) -> str:
    """D3 force-directed import graph. Click a node → file opens in detail panel."""
    import networkx as nx
    LHEX = {"control": "#ff6b6b", "service": "#45b7d1",
            "repository": "#4ecdc4", "utils": "#feca57"}
    G = build_dependency_graph(repo_path)
    try:
        pr = nx.pagerank(G, max_iter=200)
    except Exception:
        pr = {n: 1.0 for n in G.nodes}

    top_nodes = sorted(G.nodes, key=lambda x: pr.get(x, 0), reverse=True)[:50]
    top_set   = set(top_nodes)
    G_sub     = G.subgraph(top_set)

    nodes_data = [
        {
            "id":    n,
            "label": Path(n).stem,
            "full":  n,
            "color": LHEX.get(detect_layer(n), "#334155"),
            "layer": detect_layer(n),
            "rank":  round(pr.get(n, 0) * 1000, 1),
        }
        for n in top_nodes
    ]
    edges_data = [{"s": u, "t": v} for u, v in G_sub.edges()]

    nodes_json = json.dumps(nodes_data)
    edges_json = json.dumps(edges_data)

    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "html,body{margin:0;padding:0;background:#0d1117;overflow:hidden}"
        "svg{display:block;width:100%;height:100%}"
        ".node rect{rx:6;stroke-width:1.5;cursor:pointer;transition:opacity .12s}"
        ".node rect:hover{opacity:.72}"
        ".node text{font-family:'Fira Code',monospace;font-size:11px;"
        "fill:#e2e8f0;pointer-events:none;dominant-baseline:middle;text-anchor:middle}"
        ".sub{font-size:9px;fill:#64748b}"
        ".link{stroke:#1e2a3e;stroke-width:1.2;fill:none;marker-end:url(#arr)}"
        "#tt{position:fixed;display:none;background:#0d1520;border:1px solid #1e2a3e;"
        "border-radius:8px;padding:10px 14px;font-family:'Fira Code',monospace;"
        "font-size:11px;color:#e2e8f0;line-height:2;z-index:99;pointer-events:none;"
        "max-width:260px;word-break:break-all}"
        ".tt-t{color:#7ba0d0;font-weight:700;font-size:12px}"
        "#hint{position:fixed;bottom:10px;right:14px;font-family:'Fira Code',monospace;"
        "font-size:10px;color:#1e2a3e}"
        ".leg{position:fixed;top:10px;right:14px;display:flex;flex-direction:column;gap:5px}"
        ".li{display:flex;align-items:center;gap:5px;font-family:'Fira Code',monospace;"
        "font-size:10px;color:#334155}"
        ".ld{width:8px;height:8px;border-radius:2px;flex-shrink:0}"
        "</style></head><body>"
        "<div id='tt'></div>"
        "<div id='hint'>hover to inspect · drag nodes · scroll to zoom</div>"
        "<div class='leg'>"
        "<div class='li'><span class='ld' style='background:#ff6b6b'></span>control</div>"
        "<div class='li'><span class='ld' style='background:#45b7d1'></span>service</div>"
        "<div class='li'><span class='ld' style='background:#4ecdc4'></span>repository</div>"
        "<div class='li'><span class='ld' style='background:#feca57'></span>utils</div>"
        "</div>"
        "<svg id='svg'>"
        "<defs><marker id='arr' viewBox='0 -4 8 8' refX='8' refY='0'"
        " markerWidth='6' markerHeight='6' orient='auto'>"
        "<path d='M0,-4L8,0L0,4' fill='#1e2a3e'/></marker></defs>"
        "<g id='root'></g></svg>"
        "<script src='https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js'></script>"
        "<script>"
        "var NODES=__NODES__,EDGES=__EDGES__;"
        "var W=window.innerWidth,H=window.innerHeight;"
        "var svg=d3.select('#svg').attr('viewBox','0 0 '+W+' '+H);"
        "var g=d3.select('#root'),tt=document.getElementById('tt');"
        "svg.call(d3.zoom().scaleExtent([.15,4]).on('zoom',function(e){g.attr('transform',e.transform);}));"
        "var sim=d3.forceSimulation(NODES)"
        "  .force('link',d3.forceLink(EDGES).id(function(d){return d.id;}).distance(130).strength(.5))"
        "  .force('charge',d3.forceManyBody().strength(-420))"
        "  .force('x',d3.forceX(W/2).strength(.04))"
        "  .force('y',d3.forceY(function(d){return H*.1+d.rank*1.5;}).strength(.45))"
        "  .force('collide',d3.forceCollide(72));"
        "var link=g.selectAll('.link').data(EDGES).join('path').attr('class','link');"
        "var node=g.selectAll('.node').data(NODES).join('g').attr('class','node')"
        "  .call(d3.drag()"
        "    .on('start',function(e,d){if(!e.active)sim.alphaTarget(.2).restart();d.fx=d.x;d.fy=d.y;})"
        "    .on('drag', function(e,d){d.fx=e.x;d.fy=e.y;})"
        "    .on('end',  function(e,d){if(!e.active)sim.alphaTarget(0);d.fx=null;d.fy=null;}));"
        "var NW=112,NH=36;"
        "node.append('rect').attr('width',NW).attr('height',NH).attr('x',-NW/2).attr('y',-NH/2)"
        "  .attr('fill',function(d){return d.color+'22';})"
        "  .attr('stroke',function(d){return d.color;});"
        "node.append('text').attr('y',-6).text(function(d){"
        "  return d.label.length>15?d.label.slice(0,14)+'...':d.label;});"
        "node.append('text').attr('class','sub').attr('y',9).text(function(d){return d.layer;});"
        "node.on('mousemove',function(e,d){"
        "  tt.innerHTML='<div class=tt-t>'+d.full+'</div>layer: '+d.layer;"
        "  tt.style.display='block';"
        "  tt.style.left=(e.clientX+14)+'px';tt.style.top=(e.clientY-30)+'px';"
        "}).on('mouseleave',function(){tt.style.display='none';});"
        "function curvedPath(d){"
        "  var sx=d.source.x,sy=d.source.y,tx=d.target.x,ty=d.target.y,mx=(sx+tx)/2,my=(sy+ty)/2;"
        "  return 'M'+sx+','+sy+' Q'+mx+','+(my-28)+' '+tx+','+ty;}"
        "sim.on('tick',function(){"
        "  link.attr('d',curvedPath);"
        "  node.attr('transform',function(d){return 'translate('+d.x+','+d.y+')';});});"
        "</script></body></html>"
    )
    return html.replace("__NODES__", nodes_json).replace("__EDGES__", edges_json)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div style="padding:0 .3rem 1.1rem .3rem">'
        '<div class="rm-wordmark">⬡ Repo<span>Mind</span></div>'
        '<div class="rm-sub">codebase intelligence</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    indexed      = _get_indexed_repos()
    current_name = st.session_state.repo_path.name if st.session_state.repo_path else None

    st.markdown('<div class="sec" style="margin-top:0">repos</div>', unsafe_allow_html=True)
    if indexed:
        for repo in indexed:
            active  = repo["name"] == current_name
            display = repo["name"][:22] + ("…" if len(repo["name"]) > 22 else "")
            label   = ("▶ " if active else "  ") + display
            if st.button(label, key="repo_" + repo["name"], use_container_width=True,
                         type="primary" if active else "secondary"):
                if not active:
                    with st.spinner("loading…"):
                        _switch_repo(repo["path"], repo["name"])
                    st.rerun()
    else:
        st.markdown('<p style="font-size:.7rem;color:#2a3a4e;padding:.25rem 0">none yet</p>',
                    unsafe_allow_html=True)

    st.markdown('<div class="sec">index new repo</div>', unsafe_allow_html=True)
    with st.form(key="index_repo_form", clear_on_submit=False):
        github_url = st.text_input("url", placeholder="https://github.com/owner/repo",
                                   label_visibility="collapsed")
        c1, c2  = st.columns([3, 2])
        idx_btn = c1.form_submit_button("⚡ index", type="primary", use_container_width=True)
        force   = c2.checkbox("re-clone", value=False)

    if idx_btn and github_url.strip():
        try:
            bar = st.progress(0, text="cloning…")
            rp  = clone_or_update(github_url.strip(), force_reclone=force)
            bar.progress(25, text="parsing files…")
            if not collection_exists(rp) or force:
                chunks = chunk_repo(rp)
                bar.progress(55, text="embedding " + str(len(chunks)) + " chunks…")
                embed_and_store(chunks, rp)
                mark_fully_indexed(rp)
            else:
                bar.progress(55, text="using cache")
            bar.progress(80, text="building agent…")
            agent = build_agent(rp)
            bar.progress(88, text="generating summary…")
            gist  = generate_repo_gist(rp)
            bar.progress(94, text="building overview…")
            try:
                ov_content = _generate_overview_llm(gist, rp)
            except Exception:
                ov_content = _fallback_overview(gist)
            bar.progress(100, text="ready!")
            name  = rp.name
            st.session_state.repo_agents[name] = {"path": rp, "url": github_url.strip(), "agent": agent}
            st.session_state.update({
                "repo_path": rp, "agent": agent, "indexed_url": github_url.strip(),
                "chat_history": [], "gist": gist,
                "exp_file": None, "exp_explain": None, "exp_trace": None,
                "overview_content": ov_content, "overview_repo": str(rp),
                "pr_history": [], "pr_show": None, "pr_show_url": None,
            })
            st.rerun()
        except Exception as e:
            st.error("failed: " + str(e)[:100])

    if st.session_state.repo_path:
        st.markdown('<div class="sec">active</div>', unsafe_allow_html=True)
        st.markdown('<div class="repo-pill">📦 ' + st.session_state.repo_path.name + '</div>',
                    unsafe_allow_html=True)
        st.markdown("")
        rc1, rc2 = st.columns(2)
        if rc1.button("↻ refresh", use_container_width=True):
            with st.spinner("pulling…"):
                try:
                    res = incremental_reindex(st.session_state.repo_path)
                    st.success("up to date" if res["status"] == "already_current"
                               else str(res["files_reindexed"]) + " chunks updated")
                    rn = st.session_state.repo_path.name
                    ag = build_agent(st.session_state.repo_path)
                    st.session_state.agent = ag
                    st.session_state.repo_agents[rn]["agent"] = ag
                except Exception as e:
                    st.error(str(e)[:80])
        if rc2.button("⌫ clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()




# ══════════════════════════════════════════════════════════════════════════════
# BUG SCANNER HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _lang_from_ext(ext: str) -> str:
    return {".py": "python", ".java": "java", ".js": "javascript",
            ".ts": "typescript", ".go": "go", ".rb": "ruby"}.get(ext, "text")


def _scan_bugs(repo_path: Path) -> list:
    """
    Smart multi-pass bug scanner.
    Pass 1: per-file scan of top-ranked files (Python + Java + JS/TS).
    Pass 2: cross-file pattern scan — looks for systemic issues across the whole repo.
    Returns list of dicts:
      {severity, type, file, line, description, bad_code, fix, cwe, confidence}
    """
    from langchain_groq import ChatGroq
    from langchain_core.messages import SystemMessage, HumanMessage
    from config import GROQ_API_KEY, LLM_MODEL
    import concurrent.futures

    SKIP = {"__pycache__", ".venv", "venv", "node_modules", ".git", "dist", "build"}
    CODE_EXTS = {".py", ".java", ".js", ".ts", ".jsx", ".tsx", ".go", ".rb"}

    # Rank files by PageRank (most imported = highest risk)
    G  = build_dependency_graph(repo_path)
    try:
        pr = __import__("networkx").pagerank(G, max_iter=300)
    except Exception:
        pr = {n: 1.0 for n in G.nodes}

    all_code = [
        f for f in repo_path.rglob("*")
        if f.suffix in CODE_EXTS
        and not any(p.name in SKIP for p in f.parents)
        and f.stat().st_size < 80_000   # skip huge generated files
    ]
    ranked = sorted(
        all_code,
        key=lambda f: pr.get(str(f.relative_to(repo_path)), 0),
        reverse=True,
    )
    to_scan = ranked[:25]

    system_perfile = (
        "You are a world-class security and reliability engineer. "
        "Your job: find REAL, EXPLOITABLE bugs — not style issues.\n\n"
        "Categories to look for:\n"
        "  SECURITY: SQL/command injection, hardcoded secrets, path traversal, "
        "insecure deserialization, missing auth checks, XSS, SSRF\n"
        "  RELIABILITY: null/None dereference, index out of bounds, uncaught exceptions "
        "swallowing errors, infinite loops, race conditions, resource leaks\n"
        "  LOGIC: off-by-one, wrong comparison operator, mutating shared state, "
        "silent data loss, wrong variable used, incorrect algorithm\n"
        "  DATA: missing validation, type confusion, integer overflow\n\n"
        "For each bug provide a CWE id if applicable (e.g. CWE-89 for SQL injection).\n"
        "confidence: 0.0-1.0 — how certain you are this is a real bug (not hypothetical).\n"
        "Only include bugs with confidence >= 0.6.\n\n"
        "Respond ONLY with a valid JSON array. No markdown. Each element:\n"
        '{"severity":"critical|high|medium|low","type":"short category",'
        '"file":"relative/path","line":integer_or_null,'
        '"description":"what is wrong and exact impact",'
        '"bad_code":"exact problematic snippet max 4 lines",'
        '"fix":"corrected code or precise instruction",'
        '"cwe":"CWE-NNN or empty string","confidence":0.0_to_1.0}\n'
        "Return [] if no real bugs found."
    )

    llm = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=0.05, max_tokens=1400)
    bugs = []
    seen = set()

    def _scan_one(fpath):
        rel  = str(fpath.relative_to(repo_path))
        lang = _lang_from_ext(fpath.suffix)
        try:
            lines = fpath.read_text(errors="replace").splitlines()
            # Send full file up to 300 lines with line numbers for precision
            numbered = "\n".join(str(i+1).rjust(4) + "  " + l for i, l in enumerate(lines[:300]))
            src = numbered
        except Exception:
            return []
        if len(src.strip()) < 40:
            return []

        fence = lang
        prompt = (
            "File: `" + rel + "` (" + lang + ")\n\n"
            "```" + fence + "\n" + src + "\n```\n\n"
            "Scan for bugs. Return JSON array only:"
        )
        try:
            raw   = llm.invoke([SystemMessage(content=system_perfile),
                                 HumanMessage(content=prompt)]).content.strip()
            raw   = re.sub(r"^```[a-z]*\n?", "", raw)
            raw   = re.sub(r"\n?```$", "", raw.strip())
            items = json.loads(raw)
            if not isinstance(items, list):
                return []
            result = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                conf = float(item.get("confidence", 0.7))
                if conf < 0.6:
                    continue
                item["file"]       = item.get("file", rel)
                item["line"]       = item.get("line") or None
                item["severity"]   = item.get("severity", "medium").lower()
                item["cwe"]        = item.get("cwe", "")
                item["confidence"] = round(conf, 2)
                if item["severity"] not in ("critical", "high", "medium", "low"):
                    item["severity"] = "medium"
                result.append(item)
            return result
        except Exception:
            return []

    # Run per-file scans (sequential to respect rate limits)
    for fpath in to_scan:
        for bug in _scan_one(fpath):
            dedup_key = (bug["file"], str(bug["line"]), bug.get("type", ""))
            if dedup_key not in seen:
                seen.add(dedup_key)
                bugs.append(bug)

    # Pass 2: cross-file pattern scan
    # Collect all function signatures + entry points as a mini-map
    try:
        sig_lines = []
        for f in all_code[:40]:
            rel = str(f.relative_to(repo_path))
            try:
                txt = f.read_text(errors="replace").splitlines()
                sigs = [l.strip() for l in txt[:150]
                        if l.strip().startswith(("def ", "class ", "public ", "private ",
                                                  "function ", "const ", "async def "))][:8]
                if sigs:
                    sig_lines.append(rel + ": " + " | ".join(sigs[:4]))
            except Exception:
                pass

        cross_prompt = (
            "Here is a map of the codebase entry points and class/function signatures:\n\n"
            + "\n".join(sig_lines[:50])
            + "\n\nIdentify SYSTEMIC issues that span multiple files: "
            "missing input validation at boundaries, inconsistent error handling patterns, "
            "auth not enforced on all routes, secrets in config files, "
            "missing rate limiting, unsafe deserialization patterns.\n"
            "Return JSON array using same schema. Set file='' and line=null for cross-file issues. "
            "Only include confidence >= 0.65. Return [] if none found."
        )
        raw2  = llm.invoke([SystemMessage(content=system_perfile),
                             HumanMessage(content=cross_prompt)]).content.strip()
        raw2  = re.sub(r"^```[a-z]*\n?", "", raw2)
        raw2  = re.sub(r"\n?```$", "", raw2.strip())
        items2 = json.loads(raw2)
        if isinstance(items2, list):
            for item in items2:
                if not isinstance(item, dict):
                    continue
                conf = float(item.get("confidence", 0.5))
                if conf < 0.65:
                    continue
                item["severity"]   = item.get("severity", "medium").lower()
                item["cwe"]        = item.get("cwe", "")
                item["confidence"] = round(conf, 2)
                item["file"]       = item.get("file", "")
                item["line"]       = item.get("line") or None
                dedup_key = (item["file"], str(item["line"]), item.get("type", ""))
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    bugs.append(item)
    except Exception:
        pass

    ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    bugs.sort(key=lambda b: (ORDER.get(b.get("severity", "low"), 3),
                              -b.get("confidence", 0.5)))
    return bugs


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_overview, tab_intel, tab_pr, tab_bug = st.tabs(["📋  overview", "🧠  code insights", "🔎  pr review", "🐛  bug scan"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    if not st.session_state.repo_path:
        st.markdown(
            '<div class="empty-state"><h2>no repo indexed</h2>'
            '<p>paste a GitHub URL in the sidebar and click ⚡ index</p></div>',
            unsafe_allow_html=True,
        )
    else:
        rp = st.session_state.repo_path

        # Load gist (cached)
        gist = st.session_state.get("gist")
        if gist is None:
            with st.spinner("analysing repository…"):
                try:
                    gist = generate_repo_gist(rp)
                    st.session_state.gist = gist
                except Exception as e:
                    st.error("could not generate summary: " + str(e))
                    gist = None
        elif gist and "code_files" not in gist.stats:
            # refresh legacy gist cache (pre multi-language stats)
            try:
                gist = generate_repo_gist(rp)
                st.session_state.gist = gist
            except Exception:
                pass

        if gist:
            # ── Identity row ──────────────────────────────────────────────────
            st.markdown(
                '<div style="margin-bottom:1.4rem">'
                '<div style="font-family:\'Fira Code\',monospace;font-size:.58rem;color:#2a3a4e;'
                'letter-spacing:.12em;text-transform:uppercase;margin-bottom:.35rem">'
                '// repository overview</div>'
                '<div style="font-size:1.55rem;font-weight:700;color:#e2e8f0;'
                'letter-spacing:-.02em;margin-bottom:.45rem">📦 ' + gist.name + '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            # ── Stats strip ───────────────────────────────────────────────────
            code_files = gist.stats.get("code_files", gist.stats.get("py_files", 0))
            stat_bits = (
                '<span class="gist-stat">📄 ' + str(code_files) + " files</span>"
                + '<span class="gist-stat">⚡ ' + str(gist.stats.get("functions", 0)) + " fn</span>"
                + '<span class="gist-stat">📏 ' + format(gist.stats.get("total_lines", 0), ",") + " lines</span>"
            )
            ep_bits = " · ".join(
                '<code style="font-size:.65rem;color:#7ba0d0">' + e + "</code>"
                for e in gist.entry_points[:3]
            ) or '<em style="color:#2a3a4e">none detected</em>'
            stack_bits = "".join(
                '<span class="gist-stat">' + s + "</span>" for s in gist.stack
            ) or '<span class="gist-stat">General</span>'
            layer_bits = ""
            for ly in ["control", "service", "repository", "utils"]:
                cnt = gist.layers.get(ly, 0)
                if cnt == 0:
                    continue
                c  = LAYER_COLORS.get(ly, "#7a8b9e")
                lb = LAYER_LABELS.get(ly, ly)
                layer_bits += (
                    '<span class="badge" style="background:' + c + '18;color:' + c
                    + ';border:1px solid ' + c + '44">' + lb + " " + str(cnt) + "</span>"
                )

            st.markdown(
                '<div style="background:#090c10;border:1px solid #1a2332;border-radius:10px;'
                'padding:1rem 1.4rem;margin-bottom:1.2rem">'
                '<div style="margin-bottom:.55rem">' + stat_bits + '</div>'
                '<div style="margin-bottom:.5rem">' + stack_bits + '</div>'
                '<div style="margin-bottom:.4rem;font-size:.66rem;color:#2a3a4e">entry → ' + ep_bits + '</div>'
                '<div>' + layer_bits + '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            # ── Load or generate deep overview ─────────────────────────────────
            ov_key = "overview_content"
            rp_key = "overview_repo"
            # invalidate if repo changed
            if st.session_state.get(rp_key) != str(rp):
                st.session_state[ov_key] = None
                st.session_state[rp_key] = str(rp)

            if st.session_state.get(ov_key) is None:
                with st.spinner("generating overview…"):
                    try:
                        st.session_state[ov_key] = _generate_overview_llm(gist, rp)
                    except Exception:
                        st.session_state[ov_key] = _fallback_overview(gist)

            ov = st.session_state.get(ov_key)
            if not isinstance(ov, dict):
                ov = _fallback_overview(gist)
                st.session_state[ov_key] = ov

            col_l, col_r = st.columns([3, 2], gap="large")

            with col_l:
                # ── What is it ────────────────────────────────────────────────
                st.markdown('<div class="sec" style="margin-top:0">what is this project?</div>',
                            unsafe_allow_html=True)
                what_text = ov.get("what_is_it", gist.description)
                # render as bullet sentences if multiple sentences detected
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", what_text) if s.strip()]
                if len(sentences) > 1:
                    bullets_html = "".join(
                        '<div style="display:flex;align-items:flex-start;gap:.6rem;'
                        'padding:.38rem 0;border-bottom:1px solid #0f1318">'
                        '<span style="color:#7ba0d0;margin-top:.15rem;flex-shrink:0">•</span>'
                        '<span style="font-size:.87rem;color:#94a3b8;line-height:1.8">' + s + '</span>'
                        '</div>'
                        for s in sentences
                    )
                    st.markdown(
                        '<div style="background:#090c10;border:1px solid #1a2332;border-radius:8px;'
                        'padding:.6rem 1rem;margin-bottom:.5rem">' + bullets_html + '</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div style="font-size:.88rem;color:#94a3b8;line-height:1.95;'
                        'background:#090c10;border:1px solid #1a2332;border-radius:8px;'
                        'padding:1rem 1.2rem;margin-bottom:.5rem">' + what_text + '</div>',
                        unsafe_allow_html=True,
                    )

                # ── How it works ──────────────────────────────────────────────
                st.markdown('<div class="sec">how it works</div>', unsafe_allow_html=True)
                how_text = ov.get("how_it_works", "")
                import re as _re
                how_sentences = [s.strip() for s in _re.split(r"(?<=[.!?])\s+", how_text) if s.strip()]
                how_html = ""
                mono_style = "font-family:Fira Code,monospace;font-size:.6rem;color:#2a3a4e;"
                mono_style += "background:#0f1825;border:1px solid #1a2332;border-radius:3px;"
                mono_style += "padding:1px 5px;margin-top:.12rem;flex-shrink:0;white-space:nowrap"
                for i, s in enumerate(how_sentences):
                    how_html += (
                        '<div style="display:flex;align-items:flex-start;gap:.7rem;'
                        'padding:.4rem 0;border-bottom:1px solid #0f1318">'
                        '<span style="' + mono_style + '">' + str(i + 1).zfill(2) + '</span>'
                        '<span style="font-size:.86rem;color:#94a3b8;line-height:1.8">' + s + '</span>'
                        '</div>'
                    )
                st.markdown(
                    '<div style="background:#090c10;border:1px solid #1a2332;border-radius:8px;'
                    'padding:.6rem 1rem;margin-bottom:.5rem">' + how_html + '</div>',
                    unsafe_allow_html=True,
                )


                # ── Use cases ─────────────────────────────────────────────────
                use_cases = ov.get("use_cases", [])
                if use_cases:
                    st.markdown('<div class="sec">what you can do with it</div>',
                                unsafe_allow_html=True)
                    uc_html = ""
                    for uc in use_cases:
                        uc_html += (
                            '<div style="display:flex;align-items:flex-start;gap:.6rem;'
                            'padding:.42rem 0;border-bottom:1px solid #0f1318">'
                            '<span style="color:#4ecdc4;font-size:.75rem;margin-top:.18rem;flex-shrink:0">▸</span>'
                            '<span style="font-size:.84rem;color:#94a3b8;line-height:1.75">' + uc + '</span>'
                            '</div>'
                        )
                    st.markdown(
                        '<div style="background:#090c10;border:1px solid #1a2332;'
                        'border-radius:8px;padding:.5rem 1rem;margin-bottom:.5rem">'
                        + uc_html + '</div>',
                        unsafe_allow_html=True,
                    )

            with col_r:
                # ── Prerequisites ─────────────────────────────────────────────
                prereqs = ov.get("prerequisites", [])
                st.markdown('<div class="sec" style="margin-top:0">before you start</div>',
                            unsafe_allow_html=True)
                prereq_html = ""
                for i, p in enumerate(prereqs):
                    prereq_html += (
                        '<div style="display:flex;align-items:flex-start;gap:.7rem;'
                        'padding:.4rem 0;border-bottom:1px solid #0f1318">'
                        '<span style="font-family:\'Fira Code\',monospace;font-size:.6rem;'
                        'color:#2a3a4e;background:#0f1825;border:1px solid #1a2332;'
                        'border-radius:3px;padding:1px 6px;margin-top:.1rem;white-space:nowrap">'
                        + str(i + 1).zfill(2) + '</span>'
                        '<span style="font-size:.83rem;color:#94a3b8;line-height:1.7">' + p + '</span>'
                        '</div>'
                    )
                if not prereq_html:
                    prereq_html = '<span style="font-size:.8rem;color:#2a3a4e">none detected</span>'
                st.markdown(
                    '<div style="background:#090c10;border:1px solid #1a2332;'
                    'border-radius:8px;padding:.5rem 1rem;margin-bottom:1rem">'
                    + prereq_html + '</div>',
                    unsafe_allow_html=True,
                )

                # ── Folder structure (VS Code style) ──────────────────────
                st.markdown('<div class="sec">folder structure</div>', unsafe_allow_html=True)
                show_full_tree = st.checkbox("show full tree", value=False, key="show_full_tree")
                tree_depth = 6 if show_full_tree else 2
                struct_rows = _build_folder_structure(rp, max_depth=tree_depth)
                folder_notes = ov.get("folder_notes", {})
                CODE_FILE_EXTS = {".py", ".java", ".js", ".ts", ".jsx", ".tsx", ".go", ".rb"}

                def _make_tree_prefix(rows, idx):
                    row   = rows[idx]
                    depth = row["depth"]
                    if depth == 0:
                        return ""
                    ancestors = {}
                    for j in range(idx - 1, -1, -1):
                        d = rows[j]["depth"]
                        if d < depth and d not in ancestors:
                            ancestors[d] = rows[j]["is_last"]
                        if d == 0:
                            break
                    prefix = ""
                    for d in range(1, depth):
                        prefix += "    " if ancestors.get(d, False) else "&#x2502;   "
                    prefix += row["connector"].replace("└", "&#x2514;").replace("├", "&#x251C;").replace("─", "&#x2500;")
                    return prefix

                struct_html = (
                    '<div style="font-family:Fira Code,monospace;font-size:.74rem;'
                    'line-height:1.75;overflow-x:auto">'
                    '<div style="color:#7ba0d0;font-weight:700;padding:.2rem 0">'
                    '&#x1F4C1; ' + rp.name + '/</div>'
                )
                for idx, row in enumerate(struct_rows):
                    prefix   = _make_tree_prefix(struct_rows, idx)
                    is_dir   = row["is_dir"]
                    name     = row["name"]
                    key      = row["key"].rstrip("/")
                    fc       = row["fc"]
                    is_code  = (not is_dir) and (Path(name).suffix in CODE_FILE_EXTS)
                    color    = "#7ba0d0" if is_dir else ("#a8c8e8" if is_code else "#cbd5e1")
                    weight   = "600" if is_dir else "400"
                    icon     = "&#x1F4C2; " if is_dir else "&#x1F4C4; "
                    note     = folder_notes.get(key, "")
                    if key.lower() in {"readme.md", "readme.rst", "readme.txt",
                                       "app.py", "requirements.txt"}:
                        note = ""
                    fc_str   = (
                        ' <span style="color:#2a3a4e;font-size:.65rem">(' + str(fc) + ' code)</span>'
                        if is_dir and fc > 0 else ""
                    )
                    note_str = (
                        ' <span style="font-family:Manrope,sans-serif;font-size:.68rem;'
                        'color:#64748b;font-style:italic">&#x2014; ' + note + '</span>'
                        if note else ""
                    )
                    struct_html += (
                        '<div style="white-space:pre;display:flex;align-items:baseline;gap:0">'
                        '<span style="color:#1e2a3e">' + prefix + '</span>'
                        '<span style="color:' + color + ';font-weight:' + weight + '">'
                        + icon + name + '</span>'
                        + fc_str + note_str
                        + '</div>'
                    )
                struct_html += '</div>'

                st.markdown(
                    '<div style="background:#090c10;border:1px solid #1a2332;'
                    'border-radius:8px;padding:.8rem 1.1rem;max-height:500px;overflow-y:auto">'
                    + struct_html + '</div>',
                    unsafe_allow_html=True,
                )

            # ── Regenerate button (full width, below both columns) ─────────────
            st.markdown("")
            if st.button("↺ regenerate overview", key="regen_overview"):
                st.session_state[ov_key] = None
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB: CHAT
# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# TAB: CODE INTEL
# TOP  — architecture chat (cross-file questions, code flow, how things connect)
# BOTTOM — file explorer: LEFT (list + source) | RIGHT (explanation + Q&A)
# ══════════════════════════════════════════════════════════════════════════════
with tab_intel:
    if not st.session_state.agent:
        st.markdown(
            '<div class="empty-state"><h2>no repo indexed</h2>'
            '<p>paste a GitHub URL in the sidebar and click ⚡ index</p></div>',
            unsafe_allow_html=True,
        )
    else:
        rp   = st.session_state.repo_path
        SKIP = {"__pycache__", ".venv", "venv", "node_modules", ".git", "dist", "build"}
        CODE_EXTS = {"*.py", "*.java", "*.js", "*.ts", "*.jsx", "*.tsx"}
        TLABELS = {
            "search_code": "searching", "read_file": "reading",
            "grep_codebase": "grepping", "find_callers": "finding callers",
            "list_files": "listing", "trace_call_graph": "tracing",
            "trace_execution_path": "tracing execution",
        }

        # init session keys
        for _k, _v in {
            "ex_file": None, "ex_explain": None,
            "ex_qa_history": [], "ex_qa_prefill": "",
        }.items():
            if _k not in st.session_state:
                st.session_state[_k] = _v

        # ── two swappable sub-tabs ─────────────────────────────────────────────
        sub_chat, sub_explore = st.tabs(["💬  codebase chat", "🔬  file explorer"])

        # ══════════════════════════════════════════════════════════════════════
        # SUB-TAB 1 — codebase chat
        # Cross-file questions: how things connect, full code flow,
        # "what would I change to add X", stack traces across files
        # ══════════════════════════════════════════════════════════════════════
        with sub_chat:
            st.markdown(
                '<div style="display:flex;align-items:baseline;gap:.8rem;margin-bottom:.6rem">'
                '<span style="font-size:.88rem;font-weight:700;color:#e2e8f0">' + rp.name + '</span>'
                '<span style="font-family:Fira Code,monospace;font-size:.58rem;color:#2a3a4e">'
                ' · ask cross-file questions · code flow · how things connect · what to change</span>'
                '</div>',
                unsafe_allow_html=True,
            )

            for msg in st.session_state.arch_chat:
                _render_message(msg["content"], msg["role"])

            if not st.session_state.arch_chat:
                ARCH_CHIPS = [
                    "How does data flow start to finish?",
                    "What are the main entry points?",
                    "How do these files connect to each other?",
                    "Walk me through a full request end-to-end",
                    "What would I change to add feature X?",
                    "Which file should I read first?",
                    "What calls what in this codebase?",
                    "Find the most important code paths",
                ]
                sc = st.columns(4)
                for i, q in enumerate(ARCH_CHIPS):
                    if sc[i % 4].button(q, key="ach_" + str(i), use_container_width=True):
                        st.session_state["_arch_pq"] = q
                        st.rerun()

            pending_arch = st.session_state.pop("_arch_pq", None)
            arch_input   = st.chat_input("ask about architecture, code flow, how files connect…")
            arch_q       = pending_arch or arch_input

            if arch_q:
                st.session_state.arch_chat.append({"role": "user", "content": arch_q})
                lc_hist = [
                    (HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"])
                    for m in st.session_state.arch_chat[:-1]
                ]
                enriched_q = (
                    arch_q + "\n\n[Answer style: explain how files connect, "
                    "include file:line citations, describe the call flow step-by-step. "
                    "Keep it clear — beginner should follow along.]"
                )
                ans_box = st.empty()
                sts_box = st.empty()
                full    = ""
                for chunk in stream_agent(st.session_state.agent, enriched_q, lc_hist):
                    if chunk.startswith("__tool__"):
                        sts_box.markdown(
                            '<div class="tool-badge"><span class="tool-spin">⚙</span> '
                            + TLABELS.get(chunk[8:], chunk[8:]) + '</div>',
                            unsafe_allow_html=True)
                    else:
                        full += chunk
                        ans_box.markdown(
                            '<div class="msg-ai"><span class="msg-role">repomind</span>'
                            + full + '▌</div>', unsafe_allow_html=True)
                sts_box.empty()
                ans_box.empty()
                _render_message(full, "ai")
                st.session_state.arch_chat.append({"role": "assistant", "content": full})
                st.rerun()

            if st.session_state.arch_chat:
                if st.button("⌫ clear chat", key="arch_clear2"):
                    st.session_state.arch_chat = []
                    st.rerun()

        # ══════════════════════════════════════════════════════════════════════
        # SUB-TAB 2 — file explorer
        # LEFT: file list (hidden when file selected) + source viewer
        # RIGHT: plain-English explanation + chips + Q&A
        # ══════════════════════════════════════════════════════════════════════
        with sub_explore:
            left_col, right_col = st.columns([2, 5], gap="large")

            with left_col:
                if st.session_state.ex_file:
                    # focused mode — only show selected file + back button
                    fp        = st.session_state.ex_file
                    file_ext  = Path(fp).suffix
                    file_lang = _lang_from_ext(file_ext)

                    undo_c, name_c = st.columns([1, 5])
                    if undo_c.button("←", key="ex_undo", use_container_width=True):
                        st.session_state.ex_file       = None
                        st.session_state.ex_explain    = None
                        st.session_state.ex_qa_history = []
                        st.rerun()
                    name_c.markdown(
                        '<div style="padding-top:.35rem">'
                        '<span style="font-family:Fira Code,monospace;font-size:.82rem;'
                        'color:#7ba0d0;font-weight:700">' + Path(fp).name + '</span><br>'
                        '<span style="font-family:Fira Code,monospace;font-size:.57rem;'
                        'color:#2a3a4e">' + fp + '</span></div>',
                        unsafe_allow_html=True,
                    )

                    with st.expander("📄 view source", expanded=False):
                        try:
                            src_txt = (rp / fp).read_text(errors="replace")
                            st.code(src_txt[:6000], language=file_lang, line_numbers=True)
                            if len(src_txt.splitlines()) > 200:
                                st.caption("showing first 200 lines")
                        except Exception as ex:
                            st.caption("could not read: " + str(ex))

                else:
                    # browse mode — full file list
                    ex_search = st.text_input(
                        "s", placeholder="🔍  search files…",
                        label_visibility="collapsed", key="ex_search",
                    )
                    ex_layer = st.selectbox(
                        "l", ["all layers", "control", "service", "repository", "utils"],
                        label_visibility="collapsed", key="ex_layer",
                    )

                    all_files = sorted([
                        str(f.relative_to(rp))
                        for ext in CODE_EXTS
                        for f in rp.rglob(ext)
                        if not any(p.name in SKIP for p in f.parents)
                    ])
                    if ex_layer != "all layers":
                        all_files = [f for f in all_files if detect_layer(f) == ex_layer]
                    if ex_search.strip():
                        all_files = [f for f in all_files if ex_search.strip().lower() in f.lower()]

                    st.markdown(
                        '<div style="font-family:Fira Code,monospace;font-size:.57rem;'
                        'color:#2a3a4e;margin:.15rem 0 .4rem 0">' + str(len(all_files)) + ' files</div>',
                        unsafe_allow_html=True,
                    )

                    for fp in all_files[:80]:
                        layer = detect_layer(fp)
                        if st.button("○ " + Path(fp).name, key="ex_f_" + fp,
                                     use_container_width=True, help=fp):
                            st.session_state.ex_file       = fp
                            st.session_state.ex_explain    = None
                            st.session_state.ex_qa_history = []
                            st.rerun()

                    if len(all_files) > 80:
                        st.caption("showing 80 of " + str(len(all_files)))

            with right_col:
                if not st.session_state.ex_file:
                    st.markdown(
                        '<div style="height:300px;display:flex;align-items:center;'
                        'justify-content:center;border:1px dashed #1a2332;border-radius:8px">'
                        '<div style="text-align:center;color:#2a3a4e;font-size:.8rem;line-height:2.4">'
                        '← pick a file<br>'
                        '<span style="font-size:.68rem;color:#1e2a3e">'
                        'plain-English breakdown · ask anything about it</span>'
                        '</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    fp        = st.session_state.ex_file
                    file_ext  = Path(fp).suffix
                    file_lang = _lang_from_ext(file_ext)
                    layer     = detect_layer(fp)
                    lc        = LAYER_COLORS.get(layer, "#7a8b9e")
                    lbl       = LAYER_LABELS.get(layer, layer)

                    # file header pill
                    st.markdown(
                        '<div style="display:flex;align-items:center;gap:.6rem;margin-bottom:.8rem">'
                        '<span style="font-family:Fira Code,monospace;font-size:.92rem;'
                        'color:#7ba0d0;font-weight:700">' + Path(fp).name + '</span>'
                        '<span class="badge" style="background:' + lc + '18;color:' + lc
                        + ';border:1px solid ' + lc + '44">' + lbl + '</span>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                    # auto-explain on open
                    if st.session_state.ex_explain is None:
                        with st.spinner("reading " + Path(fp).name + "…"):
                            try:
                                raw_src = (rp / fp).read_text(errors="replace")
                            except Exception:
                                raw_src = ""
                            try:
                                from langchain_groq import ChatGroq
                                from langchain_core.messages import SystemMessage, HumanMessage as HMsg
                                from config import GROQ_API_KEY, LLM_MODEL
                                explain_system = (
                                    "You explain code to someone who has never coded before. "
                                    "Your tone is a smart, friendly teacher — not a textbook.\n\n"
                                    "STRUCTURE (use exactly these markdown headers):\n"
                                    "## 🎯 What this file does\n"
                                    "One sentence. What problem does this file solve? "
                                    "Use a real-world analogy (e.g. 'like a post office sorting letters').\n\n"
                                    "## ⚙️ How it works\n"
                                    "3-5 numbered steps showing the flow from input to output. "
                                    "Each step max 1 line. Use → arrows.\n\n"
                                    "## 🔑 Key functions\n"
                                    "2-4 most important functions/classes. "
                                    "For each: `name` — what goes IN, what comes OUT, plain English.\n\n"
                                    "## 🔗 Connects to\n"
                                    "Which files does this talk to? One line each: "
                                    "'sends data to X' / 'reads from Y' / 'called by Z'.\n\n"
                                    "## ⚠️ Gotchas\n"
                                    "1-2 things a beginner would trip over. Skip if nothing notable.\n\n"
                                    "Rules: max 300 words. No jargon without a 3-word explanation in brackets."
                                )
                                explain_prompt = (
                                    "File: `" + fp + "` (" + file_lang + ") in `" + rp.name + "`\n\n"
                                    "```" + file_lang + "\n" + raw_src[:3500] + "\n```\n\nExplain:"
                                )
                                llm_exp = ChatGroq(
                                    api_key=GROQ_API_KEY, model=LLM_MODEL,
                                    temperature=0.25, max_tokens=550,
                                )
                                st.session_state.ex_explain = llm_exp.invoke([
                                    SystemMessage(content=explain_system),
                                    HMsg(content=explain_prompt),
                                ]).content
                            except Exception as e:
                                st.session_state.ex_explain = "❌ " + str(e)

                    st.markdown(st.session_state.ex_explain or "")

                    st.markdown('<hr style="border-color:#1a2332;margin:.8rem 0">', unsafe_allow_html=True)

                    CHIPS = [
                        "What goes IN and OUT of this file?",
                        "Give me a real example of how this is used",
                        "Explain the most important function like I'm 10",
                        "What breaks if someone edits this wrong?",
                        "Which files send data here?",
                        "How would I add something new here?",
                    ]
                    st.markdown(
                        '<div style="font-size:.58rem;letter-spacing:.1em;text-transform:uppercase;'
                        'color:#2a3a4e;font-weight:600;margin-bottom:.4rem">quick questions</div>',
                        unsafe_allow_html=True,
                    )
                    chip_c = st.columns(2)
                    for ci, cq in enumerate(CHIPS):
                        if chip_c[ci % 2].button(cq, key="ex_chip_" + str(ci) + fp[:10],
                                                 use_container_width=True):
                            st.session_state.ex_qa_prefill = cq
                            st.session_state["_ex_quick"] = cq
                            st.rerun()

                    for qa in st.session_state.ex_qa_history:
                        st.markdown(
                            '<div style="background:#0f1825;border-left:2px solid #4a7ab5;'
                            'border-radius:4px;padding:.5rem .8rem;margin:.35rem 0;'
                            'font-size:.78rem;color:#94a3b8">'
                            '<span style="font-family:Fira Code,monospace;font-size:.57rem;'
                            'color:#4a7ab5;display:block;margin-bottom:.15rem">you asked</span>'
                            + qa["q"] + "</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            '<div class="msg-ai" style="margin-bottom:.5rem">'
                            '<span class="msg-role">repomind</span>' + qa["a"] + "</div>",
                            unsafe_allow_html=True,
                        )

                    st.markdown('<hr style="border-color:#1a2332;margin:.5rem 0">', unsafe_allow_html=True)
                    pending_quick = st.session_state.pop("_ex_quick", "")
                    prefill      = st.session_state.pop("ex_qa_prefill", "")
                    auto_value    = pending_quick or prefill
                    with st.form(key="ex_qa_form", clear_on_submit=False):
                        ex_c1, ex_c2 = st.columns([5, 1])
                        ex_q = ex_c1.text_input(
                            "q", placeholder="ask anything about " + Path(fp).name + "…",
                            label_visibility="collapsed", key="ex_q_input", value=auto_value,
                        )
                        ex_go = ex_c2.form_submit_button(
                            "ask →", type="primary",
                            use_container_width=True, key="ex_ask_btn",
                        )
                    auto_submit = bool(pending_quick)

                    if (ex_go or auto_submit) and ex_q.strip() and st.session_state.agent:
                        with st.spinner("thinking…"):
                            try:
                                ctx_q = (
                                    "I am a beginner looking at `" + fp + "` ("
                                    + file_lang + ") in `" + rp.name + "`.\n"
                                    "Question: " + ex_q + "\n\n"
                                    "Answer rules: MAX 120 words. Plain English — explain any tech term. "
                                    "Use an analogy if it helps. Code max 6 lines. "
                                    "End with: 'In short: [one sentence takeaway].'"
                                )
                                ans_box_ex = st.empty()
                                sts_box_ex = st.empty()
                                full_ex    = ""
                                for chunk in stream_agent(st.session_state.agent, ctx_q, []):
                                    if chunk.startswith("__tool__"):
                                        sts_box_ex.markdown(
                                            '<div class="tool-badge"><span class="tool-spin">⚙</span> '
                                            + TLABELS.get(chunk[8:], chunk[8:]) + "</div>",
                                            unsafe_allow_html=True,
                                        )
                                    else:
                                        full_ex += chunk
                                        ans_box_ex.markdown(
                                            '<div class="msg-ai"><span class="msg-role">repomind</span>'
                                            + full_ex + "▌</div>", unsafe_allow_html=True,
                                        )
                                sts_box_ex.empty()
                                ans_box_ex.empty()
                                st.session_state.ex_qa_history.append({"q": ex_q, "a": full_ex})
                                st.rerun()
                            except Exception as e:
                                st.error(str(e)[:120])

                    if st.session_state.ex_qa_history:
                        if st.button("⌫ clear Q&A", key="ex_clear_qa"):
                            st.session_state.ex_qa_history = []
                            st.rerun()

with tab_pr:
    if not st.session_state.repo_path:
        st.markdown('<div class="empty-state"><h2>no repo indexed</h2>'
                    '<p>index a repo first</p></div>', unsafe_allow_html=True)
    else:
        rp       = st.session_state.repo_path
        pr_hist  = st.session_state.get("pr_history", [])
        pr_result = st.session_state.get("pr_show")

        # ── header ────────────────────────────────────────────────────────────
        st.markdown(
            '<div style="margin-bottom:.8rem">'
            '<div style="font-size:.58rem;color:#2a3a4e;letter-spacing:.12em;'
            'text-transform:uppercase;font-weight:600;margin-bottom:.2rem">// automated review</div>'
            '<span style="font-size:.95rem;color:#e2e8f0;font-weight:700">PR Review</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        # ── top bar: URL input + run ──────────────────────────────────────────
        with st.form(key="pr_review_form", clear_on_submit=False):
            top_l, top_r = st.columns([6, 1])
            pr_url   = top_l.text_input(
                "pr_url", placeholder="https://github.com/owner/repo/pull/42",
                label_visibility="collapsed", key="pr_url_input",
            )
            run_review = top_r.form_submit_button(
                "⟶ review", type="primary",
                use_container_width=True, key="pr_run_btn",
            )

        if run_review:
            if not pr_url.strip():
                st.warning("paste a GitHub PR URL first")
            else:
                with st.spinner("fetching PR and deep-analysing against codebase…"):
                    try:
                        result = review_pr(pr_url.strip(), rp)
                        # Store the full URL as label — not a summary
                        pr_hist = st.session_state.get("pr_history", [])
                        pr_hist.append({
                            "url":    pr_url.strip(),
                            "result": result,
                        })
                        st.session_state["pr_history"]  = pr_hist[-8:]
                        st.session_state["pr_show"]     = result
                        st.session_state["pr_show_url"] = pr_url.strip()
                        st.rerun()
                    except Exception as e:
                        st.error("review failed: " + str(e)[:200])
                        if any(x in str(e) for x in ("GITHUB_TOKEN", "401", "403")):
                            st.info("add GITHUB_TOKEN=ghp_... to .env for private repos or to avoid rate limits")

        pr_result = st.session_state.get("pr_show")
        pr_hist   = st.session_state.get("pr_history", [])
        active_url = st.session_state.get("pr_show_url")

        rev_col, side_col = st.columns([4, 2], gap="large")

        with rev_col:
            if pr_result:
                st.markdown(pr_result)

                # follow-up Q&A
                st.markdown('<hr style="border-color:#1a2332;margin:1rem 0">', unsafe_allow_html=True)
                st.markdown(
                    '<div style="font-size:.58rem;letter-spacing:.1em;text-transform:uppercase;'
                    'color:#2a3a4e;font-weight:600;margin-bottom:.35rem">follow-up</div>',
                    unsafe_allow_html=True,
                )
                with st.form(key="pr_followup_form", clear_on_submit=False):
                    fu_c1, fu_c2 = st.columns([5, 1])
                    fu_q = fu_c1.text_input(
                        "fu", placeholder="ask anything about this PR…",
                        label_visibility="collapsed", key="pr_fu_input",
                    )
                    fu_submit = fu_c2.form_submit_button(
                        "ask →", type="primary",
                        use_container_width=True, key="pr_fu_btn",
                    )
                if fu_submit:
                    if fu_q.strip() and st.session_state.agent:
                        with st.spinner("thinking…"):
                            try:
                                ctx = (
                                    "PR URL: " + (active_url or "") + "\n"
                                    "Review:\n" + pr_result[:1800]
                                    + "\n\nFollow-up: " + fu_q
                                )
                                fu_ans = run_agent(st.session_state.agent, ctx, [])
                                st.markdown(
                                    '<div class="msg-ai"><span class="msg-role">repomind</span>'
                                    + fu_ans + '</div>',
                                    unsafe_allow_html=True,
                                )
                            except Exception as e:
                                st.error(str(e)[:120])

            elif not pr_hist:
                st.markdown(
                    '<div style="margin-top:2rem;border:1px dashed #1a2332;border-radius:8px;'
                    'padding:3rem;text-align:center;color:#2a3a4e;font-size:.82rem;line-height:2.4">'
                    'paste a GitHub PR URL above and click <b style="color:#7ba0d0">⟶ review</b><br>'
                    '<span style="font-size:.7rem">deep analysis against your indexed codebase</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div style="margin-top:2rem;border:1px dashed #1a2332;border-radius:8px;'
                    'padding:2.5rem;text-align:center;color:#2a3a4e;font-size:.82rem;line-height:1.9">'
                    'select a recent review on the right to load it here</div>',
                    unsafe_allow_html=True,
                )

        with side_col:
            # ── review covers ─────────────────────────────────────────────
            COVERS = [
                ("01", "summary", "What changed and why."),
                ("02", "impact", "Files/features affected and user-visible behavior."),
                ("03", "risks", "Security, edge cases, and failure modes."),
                ("04", "logic", "Potential bugs or wrong assumptions."),
                ("05", "tests", "Gaps that reduce confidence."),
                ("06", "verdict", "Ship/no-ship with confidence."),
            ]
            rows_html = "".join(
                '<div style="padding:.35rem 0;border-bottom:1px solid #0f1825">'
                '<div style="display:flex;align-items:center;gap:.55rem;">'
                '<span style="font-family:Fira Code,monospace;font-size:.58rem;'
                'color:#4a7ab5;flex-shrink:0">' + num + '</span>'
                '<span style="font-size:.78rem;color:#94a3b8;font-weight:600">' + lbl + '</span>'
                '</div>'
                '<div style="font-size:.64rem;color:#3a4553;margin-left:1.4rem;line-height:1.45">'
                + desc + '</div>'
                '</div>'
                for num, lbl, desc in COVERS
            )
            st.markdown(
                '<div style="background:#090c10;border:1px solid #1a2332;'
                'border-radius:8px;padding:.7rem .9rem;margin-bottom:1.1rem">'
                '<div style="font-size:.58rem;letter-spacing:.1em;text-transform:uppercase;'
                'color:#2a3a4e;font-weight:600;margin-bottom:.3rem">review covers</div>'
                + rows_html + '</div>',
                unsafe_allow_html=True,
            )

            if pr_hist:
                st.markdown(
                    '<div style="font-size:.58rem;letter-spacing:.1em;text-transform:uppercase;'
                    'color:#2a3a4e;font-weight:600;margin-bottom:.45rem">recent reviews</div>',
                    unsafe_allow_html=True,
                )
                recent = list(reversed(pr_hist[-6:]))
                for idx, h in enumerate(recent):
                    u = h.get("url", "")
                    parts = u.rstrip("/").split("/")
                    if len(parts) >= 4:
                        compact = "/".join(parts[-4:])
                    else:
                        compact = u[-50:] if len(u) > 50 else u
                    active = active_url and active_url == u
                    label  = ("● " if active else "  ") + compact
                    btype  = "primary" if active else "secondary"
                    if st.button(label, key="pr_hist_side_" + str(idx),
                                 use_container_width=True, help=u, type=btype):
                        st.session_state["pr_show"]     = h["result"]
                        st.session_state["pr_show_url"] = u
                        st.rerun()
            else:
                st.markdown(
                    '<div style="font-size:.68rem;color:#567089;line-height:1.6">'
                    'recent PR reviews will appear here once you run one.</div>',
                    unsafe_allow_html=True,
                )

# ══════════════════════════════════════════════════════════════════════════════
# TAB: BUG DETECT
# ══════════════════════════════════════════════════════════════════════════════
with tab_bug:
    if not st.session_state.repo_path:
        st.markdown(
            '<div class="empty-state"><h2>no repo indexed</h2>'
            '<p>index a repo first</p></div>',
            unsafe_allow_html=True,
        )
    else:
        rp = st.session_state.repo_path

        BUG_SEV_STYLE = {
            "critical": ("#ff6b6b", "🔴", "Critical"),
            "high":     ("#feca57", "🟡", "High"),
            "medium":   ("#45b7d1", "🔵", "Medium"),
            "low":      ("#94a3b8", "⚪", "Low"),
        }

        # ── header + scan button ───────────────────────────────────────────────
        bug_key   = "bugs_" + str(rp)
        bugs      = st.session_state.get(bug_key)
        scan_done = bugs is not None

        hd_l, hd_r = st.columns([5, 2])
        hd_l.markdown(
            '<div style="margin-bottom:.4rem">'
            '<div style="font-size:.58rem;color:#2a3a4e;letter-spacing:.12em;'
            'text-transform:uppercase;font-weight:600;margin-bottom:.2rem">// static analysis</div>'
            '<span style="font-size:.95rem;color:#e2e8f0;font-weight:700">Bug Detector</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        run_scan = hd_r.button(
            "🔍 scan repo" if not scan_done else "↺ re-scan",
            type="primary", use_container_width=True, key="bug_scan_btn",
        )

        # severity summary pills
        if scan_done and bugs:
            counts = {}
            for b in bugs:
                counts[b["severity"]] = counts.get(b["severity"], 0) + 1
            pill_html = ""
            for sev in ("critical", "high", "medium", "low"):
                n = counts.get(sev, 0)
                if n == 0:
                    continue
                col_h, ic, _ = BUG_SEV_STYLE[sev]
                pill_html += (
                    '<span style="background:' + col_h + '18;color:' + col_h
                    + ';border:1px solid ' + col_h + '44;border-radius:4px;'
                    'font-family:Fira Code,monospace;font-size:.65rem;'
                    'padding:3px 10px;margin-right:5px">'
                    + ic + " " + str(n) + " " + sev + "</span>"
                )
            st.markdown(
                '<div style="margin:.5rem 0 1rem 0">' + pill_html + '</div>',
                unsafe_allow_html=True,
            )

        if run_scan:
            with st.spinner("scanning codebase for bugs… (~30s)"):
                try:
                    result = _scan_bugs(rp)
                    st.session_state[bug_key] = result
                    st.rerun()
                except Exception as e:
                    st.error("scan failed: " + str(e)[:200])

        # ── results ────────────────────────────────────────────────────────────
        if not scan_done:
            st.markdown(
                '<div style="margin-top:2rem;border:1px dashed #1a2332;border-radius:8px;'
                'padding:3rem;text-align:center;color:#2a3a4e;font-size:.82rem;line-height:2.4">'
                'click <b style="color:#7ba0d0">🔍 scan repo</b> above<br>'
                '<span style="font-size:.7rem">scans top 25 most-imported files · '
                'real bugs only · ~30s</span>'
                '</div>',
                unsafe_allow_html=True,
            )
        elif not bugs:
            st.markdown(
                '<div style="margin-top:2rem;border:1px solid #1a2332;border-radius:8px;'
                'padding:2rem;text-align:center">'
                '<div style="font-size:1.6rem;margin-bottom:.5rem">✅</div>'
                '<div style="color:#4ecdc4;font-weight:700;font-size:.95rem;margin-bottom:.3rem">'
                'No bugs found</div>'
                '<div style="color:#2a3a4e;font-size:.75rem">the scanned files look clean</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            # severity tab toggle
            sev_groups = {s: [b for b in bugs if b.get("severity") == s]
                          for s in ("critical", "high", "medium", "low")}
            tab_labels = []
            for sev in ("critical", "high", "medium", "low"):
                g = sev_groups[sev]
                if not g:
                    continue
                col_h, ic, label = BUG_SEV_STYLE[sev]
                tab_labels.append(ic + " " + label + " (" + str(len(g)) + ")")

            bug_tabs = st.tabs(tab_labels)
            tab_idx  = 0

            for sev in ("critical", "high", "medium", "low"):
                group = sev_groups[sev]
                if not group:
                    continue
                col_h, ic, label = BUG_SEV_STYLE[sev]

                with bug_tabs[tab_idx]:
                    for i, bug in enumerate(group):
                        bfile = bug.get("file", "")
                        bline = bug.get("line")
                        btype = bug.get("type", "bug")
                        bdesc = bug.get("description", "")
                        bbad  = bug.get("bad_code", "").strip()
                        bfix  = bug.get("fix", "").strip()
                        bcwe  = bug.get("cwe", "")
                        bconf = bug.get("confidence")
                        bloc  = (bfile + (":" + str(bline) if bline else "")) or "cross-file pattern"
                        file_lang2 = _lang_from_ext(Path(bfile).suffix if bfile else ".py")

                        # badge row: type + CWE + file + confidence
                        conf_html = ""
                        if bconf is not None:
                            pct = int(float(bconf) * 100)
                            cc  = "#4ecdc4" if pct >= 85 else ("#feca57" if pct >= 70 else "#94a3b8")
                            conf_html = (
                                '<span style="font-family:Fira Code,monospace;font-size:.57rem;'
                                'color:' + cc + ';margin-left:auto">' + str(pct) + '% confidence</span>'
                            )
                        cwe_html = (
                            '<span style="font-family:Fira Code,monospace;font-size:.57rem;'
                            'color:#4a7ab5;background:#0f1825;border:1px solid #1a2332;'
                            'border-radius:3px;padding:1px 5px;margin-left:4px">' + bcwe + '</span>'
                            if bcwe else ""
                        )
                        st.markdown(
                            '<div style="display:flex;align-items:center;flex-wrap:wrap;'
                            'gap:.45rem;margin-bottom:.5rem">'
                            '<span style="background:' + col_h + '18;color:' + col_h
                            + ';border:1px solid ' + col_h + '33;border-radius:3px;'
                            'font-family:Fira Code,monospace;font-size:.6rem;padding:2px 9px;'
                            'font-weight:600">' + btype + '</span>'
                            + cwe_html
                            + '<span style="font-family:Fira Code,monospace;font-size:.6rem;'
                            'color:#2a3a4e">' + bloc + '</span>'
                            + conf_html
                            + '</div>',
                            unsafe_allow_html=True,
                        )

                        # plain-English explanation of what is wrong + why it matters
                        st.markdown(
                            '<div style="font-size:.88rem;color:#cbd5e1;line-height:1.9;'
                            'margin-bottom:.75rem">' + bdesc + '</div>',
                            unsafe_allow_html=True,
                        )

                        # the problematic code — full width, easy to read
                        if bbad:
                            st.markdown(
                                '<div style="font-size:.62rem;color:#ff6b6b;'
                                'font-family:Fira Code,monospace;font-weight:600;'
                                'margin-bottom:.25rem">✕ problematic code</div>',
                                unsafe_allow_html=True,
                            )
                            st.code(bbad, language=file_lang2)

                        # suggested fix — prose explanation + clean code block, no raw backticks
                        if bfix:
                            st.markdown(
                                '<div style="font-size:.62rem;color:#4ecdc4;'
                                'font-family:Fira Code,monospace;font-weight:600;'
                                'margin-top:.65rem;margin-bottom:.3rem">✓ suggested fix</div>',
                                unsafe_allow_html=True,
                            )

                            # Split prose from code: LLM often returns explanation then a fenced block
                            fence_match = re.search(r'```[a-z]*\n', bfix)
                            if fence_match:
                                prose_part = bfix[:fence_match.start()].strip()
                                code_part  = bfix[fence_match.end():]
                                # strip closing fence
                                code_part  = re.sub(r'\n?```\s*$', '', code_part).strip()
                            else:
                                # no fence — check if it looks like code or prose
                                first_line = bfix.strip().splitlines()[0] if bfix.strip() else ""
                                looks_code = first_line.startswith((
                                    "def ", "if ", "for ", "return ", "self.", "import ",
                                    "from ", "class ", "const ", "function ", "public ",
                                    "private ", "try:", "with ", "async ", "BASE_DIR",
                                    "requested_", "raise ", "    ",
                                )) or (bfix.count("\n") >= 2 and "=" in bfix)
                                if looks_code:
                                    prose_part = ""
                                    code_part  = bfix.strip()
                                else:
                                    prose_part = bfix.strip()
                                    code_part  = ""

                            # idea_map fallback for prose
                            idea_map = {
                                "null dereference":    "Add a None/null check before accessing the value.",
                                "sql injection":       "Use parameterised queries — never format user input into SQL.",
                                "logic error":         "Correct the condition so the branch does what you intend.",
                                "race condition":      "Use a lock or atomic operation so only one thread runs this at a time.",
                                "resource leak":       "Wrap in a with-statement so the resource is always closed.",
                                "hardcoded secret":    "Move the value to an environment variable — never put secrets in code.",
                                "missing validation":  "Validate the input before you trust it or process it.",
                                "index out of bounds": "Check the list length before indexing into it.",
                                "type confusion":      "Add a type check or explicit conversion before using the value.",
                                "missing auth check":  "Add an auth guard — verify the user has permission before continuing.",
                                "xss":                 "Escape or sanitise the output before rendering it in HTML.",
                                "path traversal":      "Resolve and validate the path — ensure it stays inside the allowed directory.",
                                "integer overflow":    "Use checked arithmetic or validate the value range first.",
                                "command injection":   "Use the subprocess list form — never interpolate user input into shell strings.",
                            }

                            display_prose = prose_part or idea_map.get(
                                btype.lower().strip(), ""
                            )

                            if display_prose:
                                st.markdown(
                                    '<div style="font-size:.83rem;color:#94a3b8;line-height:1.85;'
                                    'border-left:2px solid #4ecdc433;padding-left:.75rem;'
                                    'margin-bottom:.5rem">' + display_prose + '</div>',
                                    unsafe_allow_html=True,
                                )

                            if code_part:
                                st.code(code_part, language=file_lang2)
                            elif not display_prose:
                                # nothing split — just show raw bfix cleaned
                                clean = re.sub(r'```[a-z]*\n?', '', bfix)
                                clean = re.sub(r'\n?```', '', clean).strip()
                                st.markdown(
                                    '<div style="font-size:.84rem;color:#94a3b8;line-height:1.85;'
                                    'border-left:2px solid #4ecdc433;padding-left:.75rem">'
                                    + clean + '</div>',
                                    unsafe_allow_html=True,
                                )

                        # ask about this bug
                        st.markdown('<div style="margin-top:.65rem"></div>', unsafe_allow_html=True)
                        ask_key     = "bug_ask_" + sev + "_" + str(i)
                        ask_res_key = ask_key + "_res"
                        with st.form(key=ask_key + "_form", clear_on_submit=False):
                            ba1, ba2 = st.columns([5, 1])
                            bug_q = ba1.text_input(
                                "q", placeholder="ask about this bug…",
                                label_visibility="collapsed", key=ask_key,
                            )
                            bug_submit = ba2.form_submit_button(
                                "ask →", type="primary",
                                use_container_width=True, key=ask_key + "_btn",
                            )
                        if bug_submit:
                            if bug_q.strip() and st.session_state.agent:
                                with st.spinner("thinking…"):
                                    try:
                                        ctx = (
                                            "Bug in `" + bfile + "`"
                                            + (" line " + str(bline) if bline else "") + "\n"
                                            "Type: " + btype + " | Severity: " + sev + "\n"
                                            "Explanation: " + bdesc + "\n"
                                            "Problematic code:\n```\n" + bbad + "\n```\n\n"
                                            "User question: " + bug_q
                                        )
                                        ans = run_agent(st.session_state.agent, ctx, [])
                                        st.session_state[ask_res_key] = ans
                                    except Exception as e:
                                        st.error(str(e)[:120])

                        if st.session_state.get(ask_res_key):
                            st.markdown(
                                '<div class="msg-ai" style="margin-bottom:.8rem">'
                                '<span class="msg-role">repomind</span>'
                                + st.session_state[ask_res_key] + '</div>',
                                unsafe_allow_html=True,
                            )

                        if i < len(group) - 1:
                            st.markdown(
                                '<hr style="border-color:#1a2332;margin:.5rem 0 1.2rem 0">',
                                unsafe_allow_html=True,
                            )

                tab_idx += 1
