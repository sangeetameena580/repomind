"""
features/pr_reviewer.py
-----------------------
PR Review with BLAST RADIUS analysis.

What's new vs v1:
  - Extracts every changed function name from the diff
  - Runs find_callers on each → shows what breaks downstream
  - Structured output: Summary / Blast Radius / Issues / Verdict
  - Works with raw diff paste OR GitHub PR URL
"""

from __future__ import annotations
import re
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from config import GROQ_API_KEY, LLM_MODEL, MAX_TOKENS
from rag.retriever import hybrid_search


# ── Prompts ────────────────────────────────────────────────────────────────────

PR_REVIEW_SYSTEM = """\
You are a senior software engineer doing a thorough, honest code review.

You will receive:
1. The PR diff (what changed)
2. Blast radius report (what other code calls the changed functions)
3. Relevant codebase context (existing code this diff touches)

Structure your review EXACTLY like this:

## 🎯 What This PR Does
One clear paragraph. What problem does it solve? What approach does it take?

## 💥 Blast Radius
List every function/class that was changed and what calls it.
For each: is the change safe for callers, or could it break them?

## 🐛 Issues Found
For each issue:
- **[CRITICAL/HIGH/MEDIUM/LOW]** `file:line` — description + suggested fix

If no issues: "✅ No issues found."

## ✅ What's Done Well
2-3 specific things that are good about this change.

## 🧪 Tests Needed
Exactly what test cases should be written for this change.

## 🏁 Verdict
**APPROVE** or **REQUEST CHANGES** — one sentence reason.

Be direct. Be specific. Cite file:line for every claim.
"""


# ── Blast radius engine ────────────────────────────────────────────────────────

def _extract_changed_functions(diff: str) -> list[str]:
    """
    Pull out function/method names that were modified in the diff.
    Looks for: def foo(, class Foo(, function foo(, const foo =
    on lines that start with + or - (changed lines).
    """
    changed = [l[1:] for l in diff.splitlines()
               if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]

    names = []
    patterns = [
        r"def\s+(\w+)\s*\(",           # Python function
        r"class\s+(\w+)[\s:(]",        # Python/JS class
        r"function\s+(\w+)\s*\(",      # JS function
        r"const\s+(\w+)\s*=.*=>",      # JS arrow function
        r"async\s+def\s+(\w+)\s*\(",   # Python async
        r"async\s+function\s+(\w+)",   # JS async
        r"(?:public|protected|private|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\(",  # Java method
    ]
    for line in changed:
        for pat in patterns:
            m = re.search(pat, line)
            if m:
                names.append(m.group(1))

    # Deduplicate, filter noise
    seen = set()
    result = []
    for n in names:
        if n not in seen and len(n) > 2 and n not in {"def", "class", "function"}:
            seen.add(n)
            result.append(n)
    return result


def _find_callers_in_repo(repo_path: Path, function_names: list[str]) -> dict[str, list[str]]:
    """
    For each changed function, find every file:line that calls it.
    Returns dict: {function_name: ["file.py:12  result = foo(x)", ...]}
    """
    results: dict[str, list[str]] = {}

    skip = {"__pycache__", "node_modules", ".git", ".venv", "venv"}
    source_exts = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java"}

    all_files = [
        f for f in repo_path.rglob("*")
        if f.is_file()
        and f.suffix in source_exts
        and not any(p.name in skip for p in f.parents)
    ]

    for fn_name in function_names:
        pattern = f"{fn_name}("
        callers = []
        for fpath in all_files:
            try:
                lines = fpath.read_text(errors="replace").splitlines()
            except Exception:
                continue
            rel = str(fpath.relative_to(repo_path))
            for i, line in enumerate(lines, 1):
                if pattern in line and not line.strip().startswith(("def ", "function ")):
                    callers.append(f"`{rel}:{i}` → `{line.strip()[:80]}`")
            if len(callers) > 10:
                callers.append("…and more")
                break
        results[fn_name] = callers

    return results


def _format_blast_radius(blast: dict[str, list[str]]) -> str:
    if not blast:
        return "No function-level changes detected in diff."

    lines = []
    for fn, callers in blast.items():
        if callers:
            lines.append(f"**`{fn}()`** — called in {len(callers)} place(s):")
            lines.extend(f"  - {c}" for c in callers[:8])
        else:
            lines.append(f"**`{fn}()`** — not called anywhere else (safe to change freely)")
    return "\n".join(lines)


# ── GitHub fetch ───────────────────────────────────────────────────────────────

def _fetch_github_pr_diff(pr_url: str) -> str:
    import os
    from github import Github

    match = re.search(r"github\.com/([^/]+)/([^/]+)/pull/(\d+)", pr_url)
    if not match:
        raise ValueError(f"Cannot parse GitHub PR URL: {pr_url!r}")

    owner, repo_name, pr_num = match.group(1), match.group(2), int(match.group(3))
    token = os.getenv("GITHUB_TOKEN", "")
    g     = Github(token or None)
    pr    = g.get_repo(f"{owner}/{repo_name}").get_pull(pr_num)

    parts = [f"PR #{pr_num}: {pr.title}\n\n{pr.body or '(no description)'}\n"]
    for f in pr.get_files():
        parts.append(f"--- {f.filename}\n{f.patch or '[binary or empty]'}")
    return "\n\n".join(parts)[:14000]


# ── Public API ─────────────────────────────────────────────────────────────────

def review_pr(diff_or_url: str, repo_path: Path) -> str:
    """
    Full PR review with blast radius.

    Args:
        diff_or_url: Raw git diff text OR GitHub PR URL
        repo_path:   Local indexed repo for context + blast radius search

    Returns:
        Markdown-formatted review.
    """
    # Resolve diff
    if diff_or_url.strip().startswith("https://github.com") and "/pull/" in diff_or_url:
        diff = _fetch_github_pr_diff(diff_or_url.strip())
    else:
        diff = diff_or_url

    # ── Blast radius ────────────────────────────────────────────────────────
    changed_fns   = _extract_changed_functions(diff)
    blast_raw     = _find_callers_in_repo(repo_path, changed_fns)
    blast_section = _format_blast_radius(blast_raw)

    # ── RAG context ─────────────────────────────────────────────────────────
    context_query = " ".join(changed_fns[:8]) or _extract_context_query(diff)
    hits          = hybrid_search(repo_path, context_query, top_k=5)
    context       = "\n\n".join(
        f"**{h['metadata']['citation']}**\n```\n{h['content'][:600]}\n```"
        for h in hits
    )

    # ── LLM review ──────────────────────────────────────────────────────────
    user_msg = f"""## Diff
```diff
{diff[:5000]}
```

## Blast Radius (auto-computed)
{blast_section}

## Relevant Codebase Context
{context[:3000]}
"""

    llm    = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=0.1, max_tokens=2048)
    result = llm.invoke([
        SystemMessage(content=PR_REVIEW_SYSTEM),
        HumanMessage(content=user_msg),
    ])
    return result.content


def _extract_context_query(diff: str) -> str:
    added  = [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    text   = " ".join(added[:30])
    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", text)
    return " ".join(list(dict.fromkeys(tokens))[:12]) or "code changes"
