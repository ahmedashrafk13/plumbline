"""Tools the support agent can call. Each call is traced as a ``tool`` span."""
from __future__ import annotations

import json
import re

from plumbline.llm import Tool
from plumbline.sdk import trace

from .data import KB, ORDERS

TOOLS = [
    Tool(name="lookup_order",
         description="Look up the current status of an Acme order by its id (format A-12345).",
         parameters={"type": "object", "properties": {"order_id": {"type": "string"}},
                     "required": ["order_id"], "additionalProperties": False}),
    Tool(name="search_kb",
         description="Search Acme's policy knowledge base (returns, refunds, shipping, "
                     "cancellations, warranty, accounts, gift cards).",
         parameters={"type": "object", "properties": {"query": {"type": "string"}},
                     "required": ["query"], "additionalProperties": False}),
]


@trace(name="tool.lookup_order", kind="tool")
def lookup_order(order_id: str) -> str:
    o = ORDERS.get(order_id.strip().upper())
    if o is None:
        return json.dumps({"error": f"no order {order_id}"})
    return json.dumps(o)


@trace(name="tool.search_kb", kind="retrieval")
def search_kb(query: str, k: int = 2) -> str:
    q = query.lower()
    words = set(re.findall(r"[a-z]+", q))
    scored = []
    for d in KB:
        score = sum(2 for kw in d["keywords"] if kw in q)
        score += len(words & set(re.findall(r"[a-z]+", d["title"].lower())))
        if score:
            scored.append((score, d))
    scored.sort(key=lambda x: -x[0])
    return json.dumps([{"id": d["id"], "title": d["title"], "text": d["answer"]}
                       for _, d in scored[:k]])


def run_tool(name: str, args: dict) -> str:
    if name == "lookup_order":
        return lookup_order(str(args.get("order_id", "")))
    if name == "search_kb":
        return search_kb(str(args.get("query", "")))
    return json.dumps({"error": f"unknown tool {name}"})
