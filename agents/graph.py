"""
agents/graph.py — Groq SDK direct call, schema sanitized for llama-3.3-70b-versatile
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Literal, Any

import groq as _groq
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage
)
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import Annotated, TypedDict

from config import GROQ_API_KEY, LLM_MODEL, LLM_TEMP, MAX_TOKENS
from agents.tools import build_tools


SYSTEM_PROMPT = """\
You are RepoMind, an expert AI software engineer assistant.
You have full access to a code repository via tools.

Your job:
1. Answer questions with precise, cited explanations.
2. Always cite sources as plain text like:  src/search.py:34
3. Use tools to verify — never invent code.
4. Search first, then read specific files for detail.
"""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ── Message converter ─────────────────────────────────────────────────────────

def _to_groq_messages(messages: list) -> list[dict]:
    out = []
    for m in messages:
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": str(m.content)})
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": str(m.content)})
        elif isinstance(m, AIMessage):
            msg: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if getattr(m, "tool_calls", None):
                msg["tool_calls"] = [
                    {
                        "id":       tc["id"],
                        "type":     "function",
                        "function": {
                            "name":      tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in m.tool_calls
                ]
            out.append(msg)
        elif isinstance(m, ToolMessage):
            out.append({
                "role":         "tool",
                "tool_call_id": m.tool_call_id,
                "content":      str(m.content),
            })
    return out


# ── Tool schema builder ───────────────────────────────────────────────────────

def _clean_property(prop: dict) -> dict:
    """Strip 'title' and other Pydantic noise from a single property dict."""
    KEEP = {"type", "description", "enum", "items", "anyOf", "default"}
    return {k: v for k, v in prop.items() if k in KEEP}


def _to_groq_tools(tools: list[BaseTool]) -> list[dict]:
    """
    Build clean Groq-compatible tool schemas.

    The Pydantic v2 schema for LangChain @tool looks like:
      {
        "title": "search_code",           ← must remove (top level)
        "description": "long docstring",  ← must remove (goes to function.description)
        "type": "object",
        "properties": {
          "query": {
            "title": "Query",             ← must remove (property level)
            "type": "string"
          }
        },
        "required": ["query"]
      }

    llama-3.3-70b-versatile generates XML tool calls when it sees
    non-standard fields like "title" or a multiline "description" in parameters.
    """
    result = []
    for t in tools:
        try:
            raw = t.args_schema.model_json_schema()   # pydantic v2
        except AttributeError:
            raw = t.args_schema.schema()              # pydantic v1 fallback

        # Build clean parameters block
        props = {}
        for name, prop in raw.get("properties", {}).items():
            props[name] = _clean_property(prop)

        parameters = {
            "type":       "object",
            "properties": props,
        }
        if raw.get("required"):
            parameters["required"] = raw["required"]

        # Use the tool's own description (single clean line), not the schema blob
        description = (t.description or "").split("\n")[0].strip()

        result.append({
            "type": "function",
            "function": {
                "name":        t.name,
                "description": description,
                "parameters":  parameters,
            },
        })
    return result


# ── Groq API call ─────────────────────────────────────────────────────────────

def _call_groq(client: _groq.Groq, groq_tools: list, messages: list) -> AIMessage:
    groq_msgs = _to_groq_messages(messages)

    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model       = LLM_MODEL,
                messages    = groq_msgs,
                tools       = groq_tools,
                tool_choice = "auto",
                temperature = LLM_TEMP,
                max_tokens  = MAX_TOKENS,
                stream      = False,
            )
            break
        except _groq.RateLimitError:
            wait = 20 * (attempt + 1)
            print(f"[agent] Rate limit, waiting {wait}s…")
            time.sleep(wait)
    else:
        raise RuntimeError("Rate limit exceeded after retries")

    choice  = resp.choices[0].message
    content = choice.content or ""

    if choice.tool_calls:
        lc_tool_calls = [
            {
                "id":   tc.id,
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments),
                "type": "tool_call",
            }
            for tc in choice.tool_calls
        ]
        return AIMessage(content=content, tool_calls=lc_tool_calls)

    return AIMessage(content=content)


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_agent(repo_path: Path):
    tools      = build_tools(repo_path)
    tool_node  = ToolNode(tools)
    groq_tools = _to_groq_tools(tools)
    client     = _groq.Groq(api_key=GROQ_API_KEY)

    # Debug: print exactly what we're sending to Groq
    print("[agent] Tool schemas sent to Groq:")
    for gt in groq_tools:
        print(" ", gt["function"]["name"], "→", json.dumps(gt["function"]["parameters"]))

    def agent_node(state: AgentState):
        messages = list(state["messages"])
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        return {"messages": [_call_groq(client, groq_tools, messages)]}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        return "__end__"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "agent")

    return graph.compile()


# ── Public helpers ────────────────────────────────────────────────────────────

def run_agent(agent, question: str, history: list | None = None) -> str:
    messages = list(history or []) + [HumanMessage(content=question)]
    result   = agent.invoke({"messages": messages})
    final    = result["messages"][-1]
    return final.content if hasattr(final, "content") else str(final)


def stream_agent(agent, question: str, history: list | None = None):
    """
    Yields:
      "__tool__<name>"  — each time a tool finishes (UI status)
      "<text>"          — the final answer
    """
    messages = list(history or []) + [HumanMessage(content=question)]

    for step in agent.stream({"messages": messages}, stream_mode="values"):
        msgs = step.get("messages", [])
        if not msgs:
            continue
        last = msgs[-1]

        if isinstance(last, ToolMessage):
            yield f"__tool__{last.name}"
        elif isinstance(last, AIMessage):
            content    = getattr(last, "content", "")
            tool_calls = getattr(last, "tool_calls", [])
            if content and not tool_calls and isinstance(content, str):
                yield content