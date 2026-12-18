"""Newsletter Agent built with LangGraph.

Flow:  plan -> research -> select -> summarize -> write -> critique --(revise loop)--> [human_review] -> send

* Tools (LangChain @tool): web_search, fetch_article, render_newsletter, simulate_send
* LLM skills: planner, ranker, summarizer, writer, critic
* Self-reflection: `critique` scores the draft; below threshold it loops back to `write` (bounded).
* Modes: "autonomous" runs straight through; "human" pauses at `human_review` using LangGraph `interrupt`.
"""
from __future__ import annotations

import json
import operator
import re
import uuid
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Any, Iterator, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import prompts, tools
from .llm import get_llm

DEFAULT_GOAL = "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
NUM_ARTICLES = 7
MIN_ARTICLES = 5
MAX_AUTO_REVISIONS = 2
PASS_THRESHOLD = 8

NODE_LABELS = {
    "plan": "🧭 Planning", "research": "🔎 Researching", "select": "📰 Selecting & reading articles",
    "summarize": "✂️ Summarizing", "write": "✍️ Writing newsletter", "critique": "🧐 Self-critique",
    "human_review": "🙋 Human review", "send": "📬 Sending",
}


class AgentState(TypedDict, total=False):
    goal: str
    mode: str                      # "autonomous" | "human"
    llm_config: dict
    plan: dict
    candidates: list[dict]
    selected: list[dict]
    summaries: list[dict]
    draft: dict
    html: str
    markdown: str
    critique: dict
    auto_revisions: int
    human_feedback: str
    decision: str                  # "approve" | "revise" | "reject"
    status: str                    # "sent" | "rejected"
    result: dict
    log: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------- LLM helpers
def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def _ask(cfg: dict, system: str, user: str) -> str:
    return _text(get_llm(cfg).invoke([("system", system), ("human", user)]).content)


def _parse_json(raw: str) -> Any:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        s, e = raw.find(opener), raw.rfind(closer)
        if s != -1 and e > s:
            try:
                return json.loads(raw[s:e + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError("no valid JSON in model output")


def _ask_json(cfg: dict, system: str, user: str) -> Any:
    sys_msg = system + "\n\nRespond with ONLY valid JSON, no markdown fences, no commentary."
    raw = _ask(cfg, sys_msg, user)
    try:
        return _parse_json(raw)
    except ValueError:
        raw = _ask(cfg, sys_msg, f"Your previous reply was not valid JSON. Return only the JSON.\n\n{raw}\n\nOriginal request:\n{user}")
        return _parse_json(raw)


# --------------------------------------------------------------------------- nodes
def plan_node(state: AgentState) -> dict:
    cfg = state["llm_config"]
    try:
        plan = _ask_json(cfg, prompts.PLAN.format(today=datetime.now().strftime("%B %d, %Y")), state["goal"])
        assert plan.get("search_queries")
    except Exception:
        plan = {"topic": "latest AI agent news", "audience": "AI engineers and product builders",
                "tone": "clear, concise, informed",
                "search_queries": ["AI agents news", "agentic AI launch", "LLM agent framework release", "autonomous AI agents enterprise"],
                "selection_criteria": ["recent", "relevant to AI agents", "credible source"]}
    return {"plan": plan, "log": [f"Plan: topic='{plan['topic']}', {len(plan['search_queries'])} search queries"]}


def research_node(state: AgentState) -> dict:
    seen, cands, log = set(), [], []
    for q in state["plan"]["search_queries"]:
        results = tools.web_search.invoke({"query": q, "max_results": 8})
        log.append(f"🔧 web_search('{q}') → {len(results)} results")
        for r in results:
            key = re.sub(r"[?#].*$", "", r["url"]).rstrip("/").lower()
            if r["url"] and key not in seen:
                seen.add(key)
                cands.append({**r, "id": len(cands)})
    if not cands:
        raise RuntimeError("Web search returned no results. Check your network / search backend.")
    return {"candidates": cands[:40], "log": log + [f"Collected {len(cands)} unique candidate articles"]}


def select_node(state: AgentState) -> dict:
    cfg, plan, cands = state["llm_config"], state["plan"], state["candidates"]
    listing = "\n".join(f"[{c['id']}] {c['title']} — {c['source']} ({c['date']}): {c['snippet'][:160]}" for c in cands)
    system = prompts.SELECT.format(topic=plan["topic"], audience=plan["audience"],
                                   criteria="; ".join(plan.get("selection_criteria", [])), n=NUM_ARTICLES)
    try:
        ids = _ask_json(cfg, system, listing).get("selected_ids", [])
    except Exception:
        ids = []
    valid = {c["id"] for c in cands}
    chosen = [i for i in dict.fromkeys(ids) if isinstance(i, int) and i in valid][:NUM_ARTICLES]
    for c in cands:                                   # top up if the model returned too few
        if len(chosen) >= MIN_ARTICLES:
            break
        if c["id"] not in chosen:
            chosen.append(c["id"])
    by_id = {c["id"]: c for c in cands}
    selected, log = [], [f"Editor selected {len(chosen)} articles"]
    for i in chosen:
        art = dict(by_id[i])
        art["content"] = tools.fetch_article.invoke({"url": art["url"]}) or art["snippet"]
        log.append(f"🔧 fetch_article({art['source']}) → {len(art['content'])} chars")
        selected.append(art)
    return {"selected": selected, "log": log}


def summarize_node(state: AgentState) -> dict:
    cfg, out, log = state["llm_config"], [], []
    for a in state["selected"]:
        try:
            s = _ask_json(cfg, prompts.SUMMARIZE, f"Title: {a['title']}\nSource: {a['source']}\n\n{a['content']}")
            assert s.get("summary")
        except Exception:
            s = {"headline": a["title"], "summary": a["snippet"], "why_it_matters": ""}
            log.append(f"⚠️ summarizer fallback for article {a['id']}")
        out.append({"id": a["id"], "headline": s.get("headline") or a["title"],
                    "summary": s["summary"], "why_it_matters": s.get("why_it_matters", "")})
    return {"summaries": out, "log": log + [f"Summarized {len(out)} articles"]}


def _assemble(state: AgentState, draft: dict) -> dict:
    """Merge LLM-written text with trusted metadata (URL/source/date come from search, never from the LLM)."""
    sel = {a["id"]: a for a in state["selected"]}
    base = {s["id"]: s for s in state["summaries"]}
    wrote = {it.get("id"): it for it in draft.get("items", []) if isinstance(it, dict)}
    items = []
    for sid in [it.get("id") for it in draft.get("items", []) if it.get("id") in sel] + list(sel):
        if sid in [i["_id"] for i in items]:
            continue
        w, b, a = wrote.get(sid, {}), base[sid], sel[sid]
        items.append({"_id": sid, "headline": w.get("headline") or b["headline"],
                      "summary": w.get("summary") or b["summary"],
                      "why_it_matters": w.get("why_it_matters") or b["why_it_matters"],
                      "url": a["url"], "source": a["source"], "date": a["date"]})
    for i in items:
        i.pop("_id")
    return {"subject": draft.get("subject", "AI Agents Weekly"), "preheader": draft.get("preheader", ""),
            "intro": draft.get("intro", ""), "items": items, "takeaways": draft.get("takeaways", []),
            "outro": draft.get("outro", ""), "week_of": datetime.now().strftime("%b %d, %Y")}


def write_node(state: AgentState) -> dict:
    cfg, plan = state["llm_config"], state["plan"]
    system = prompts.WRITE.format(topic=plan["topic"], audience=plan["audience"], tone=plan["tone"])
    user = "Article summaries:\n" + json.dumps(state["summaries"], indent=1)
    feedback = []
    if state.get("critique") and state.get("draft"):
        c = state["critique"]
        feedback.append("Editor critique to address:\n- " + "\n- ".join(c.get("issues", []) + c.get("suggestions", [])))
    if state.get("human_feedback"):
        feedback.append("Human reviewer feedback (highest priority):\n" + state["human_feedback"])
    if feedback and state.get("draft"):
        user += "\n\nPrevious draft:\n" + json.dumps(state["draft"], indent=1) + "\n\n" + "\n\n".join(feedback)
    draft = _assemble(state, _ask_json(cfg, system, user))
    rendered = tools.render_newsletter.invoke({"newsletter": draft})
    verb = "Revised" if state.get("draft") else "Wrote first"
    return {"draft": draft, "html": rendered["html"], "markdown": rendered["markdown"], "human_feedback": "",
            "log": [f"{verb} draft: '{draft['subject']}'", "🔧 render_newsletter → HTML + Markdown"]}


def critique_node(state: AgentState) -> dict:
    cfg, draft = state["llm_config"], state["draft"]
    try:
        c = _ask_json(cfg, prompts.CRITIQUE.format(threshold=PASS_THRESHOLD),
                      "Sources:\n" + json.dumps(state["summaries"], indent=1) + "\n\nDraft:\n" + json.dumps(draft, indent=1))
    except Exception:
        c = {"overall": PASS_THRESHOLD, "issues": [], "suggestions": [], "verdict": "pass", "scores": {}}
    issues = list(c.get("issues", []))
    # deterministic checks on top of the LLM critic
    if not MIN_ARTICLES <= len(draft["items"]) <= NUM_ARTICLES:
        issues.append(f"Newsletter must contain {MIN_ARTICLES}-{NUM_ARTICLES} articles.")
    if len(draft["subject"]) > 70:
        issues.append("Subject line is longer than 70 characters.")
    c["issues"] = issues
    overall = float(c.get("overall", 0) or 0)
    needs_fix = c.get("verdict") != "pass" or overall < PASS_THRESHOLD or bool(
        [i for i in issues if "must contain" in i or "Subject line is longer" in i])
    revisions = state.get("auto_revisions", 0)
    c["needs_revision"] = needs_fix and revisions < MAX_AUTO_REVISIONS
    msg = f"Critic score {overall}/10 → " + ("revising" if c["needs_revision"] else "accepted")
    return {"critique": c, "auto_revisions": revisions + (1 if c["needs_revision"] else 0), "log": [msg]}


def human_review_node(state: AgentState) -> dict:
    decision = interrupt({"subject": state["draft"]["subject"], "html": state["html"],
                          "markdown": state["markdown"], "critique": state.get("critique", {})})
    action = (decision or {}).get("action", "approve")
    fb = (decision or {}).get("feedback", "")
    if action == "revise":
        return {"decision": "revise", "human_feedback": fb, "auto_revisions": 0,
                "log": [f"Human requested changes: {fb or '(no details)'}"]}
    return {"decision": action, "log": [f"Human decision: {action}"]}


def send_node(state: AgentState) -> dict:
    if state.get("decision") == "reject":
        return {"status": "rejected", "log": ["Newsletter rejected by human reviewer — nothing sent"]}
    subs = tools.load_subscribers()
    res = tools.simulate_send.invoke({"subject": state["draft"]["subject"], "html": state["html"],
                                      "markdown": state["markdown"], "recipients": subs})
    return {"status": "sent", "result": res, "log": [f"🔧 simulate_send → {len(subs)} subscribers, saved to {res['folder']}"]}


# --------------------------------------------------------------------------- routing / graph
def after_critique(state: AgentState) -> str:
    if state["critique"]["needs_revision"]:
        return "write"
    return "human_review" if state["mode"] == "human" else "send"


def after_human(state: AgentState) -> str:
    return "write" if state["decision"] == "revise" else "send"


@lru_cache(maxsize=1)
def get_graph():
    g = StateGraph(AgentState)
    for name, fn in [("plan", plan_node), ("research", research_node), ("select", select_node),
                     ("summarize", summarize_node), ("write", write_node), ("critique", critique_node),
                     ("human_review", human_review_node), ("send", send_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "research")
    g.add_edge("research", "select")
    g.add_edge("select", "summarize")
    g.add_edge("summarize", "write")
    g.add_edge("write", "critique")
    g.add_conditional_edges("critique", after_critique, ["write", "human_review", "send"])
    g.add_conditional_edges("human_review", after_human, ["write", "send"])
    g.add_edge("send", END)
    return g.compile(checkpointer=MemorySaver())


# --------------------------------------------------------------------------- public API
def stream_newsletter_agent(goal: str = DEFAULT_GOAL, mode: str = "autonomous", llm_config: dict | None = None,
                            thread_id: str | None = None, resume: dict | None = None) -> Iterator[dict]:
    """Yield events: {'type': 'node'|'interrupt'|'done', ...}. Pass `resume` to continue a paused run."""
    graph = get_graph()
    thread_id = thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    inp: Any = Command(resume=resume) if resume is not None else {
        "goal": goal, "mode": mode, "llm_config": llm_config or {}, "auto_revisions": 0, "log": []}
    for chunk in graph.stream(inp, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                yield {"type": "interrupt", "thread_id": thread_id, "payload": update[0].value}
            else:
                yield {"type": "node", "node": node, "update": update, "thread_id": thread_id}
    snap = graph.get_state(config)
    yield {"type": "done", "thread_id": thread_id, "state": snap.values, "awaiting_review": bool(snap.next)}


def run_newsletter_agent(goal: str = DEFAULT_GOAL, mode: str = "autonomous", llm_config: dict | None = None,
                         review_callback=None, on_event=None) -> dict:
    """One call does the whole job.

    mode="autonomous": runs end-to-end and returns the final state.
    mode="human": pauses before sending. If `review_callback(payload)->{'action','feedback'}` is given the
    loop is handled here (used by the CLI); otherwise returns {'status': 'awaiting_review', 'thread_id': ...}.
    """
    resume, thread_id = None, uuid.uuid4().hex
    while True:
        pending = None
        for ev in stream_newsletter_agent(goal, mode, llm_config, thread_id, resume):
            if on_event:
                on_event(ev)
            if ev["type"] == "interrupt":
                pending = ev["payload"]
            if ev["type"] == "done":
                final = ev["state"]
        if pending is None:
            return final
        if review_callback is None:
            return {**final, "status": "awaiting_review", "thread_id": thread_id, "review_payload": pending}
        resume = review_callback(pending)