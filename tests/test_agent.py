"""Offline tests: fake LLM + fake search, so no API keys or network needed."""
import json

import pytest
from langchain_core.messages import AIMessage

from newsletter_agent import run_newsletter_agent, tools
from newsletter_agent.llm import set_llm_override


class FakeLLM:
    def __init__(self, critique_scores=(5, 9)):
        self.critique_scores = list(critique_scores)
        self.calls = []

    def invoke(self, messages):
        system, user = messages[0][1], messages[1][1]
        task = system.split("]")[0].replace("[TASK:", "") if system.startswith("[TASK:") else "summarize" if "summarise one" in system else "?"
        self.calls.append(task)
        if task == "plan":
            out = {"topic": "AI agents", "audience": "devs", "tone": "crisp",
                   "search_queries": ["q1", "q2"], "selection_criteria": ["recent"]}
        elif task == "select":
            out = {"selected_ids": [0, 1, 2, 3, 4, 5, 6, 99]}   # 99 is invalid → must be dropped
        elif task == "summarize":
            out = {"headline": "H", "summary": "Sum.", "why_it_matters": "Because."}
        elif task == "write":
            out = {"subject": "AI Agents Weekly: 7 stories", "preheader": "p", "intro": "i",
                   "items": [{"id": i, "headline": f"Story {i}", "summary": "s", "why_it_matters": "w"} for i in range(7)],
                   "takeaways": ["a", "b", "c"], "outro": "bye"}
        elif task == "critique":
            score = self.critique_scores.pop(0) if len(self.critique_scores) > 1 else self.critique_scores[0]
            out = {"overall": score, "issues": ["too dry"] if score < 8 else [], "suggestions": [],
                   "verdict": "pass" if score >= 8 else "revise", "scores": {}}
        else:
            raise AssertionError(f"unexpected prompt: {system[:60]}")
        return AIMessage(content="```json\n" + json.dumps(out) + "\n```")


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "subscribers.json").write_text('["a@x.com","b@x.com"]')
    monkeypatch.setattr(tools, "_search_backend", lambda q, n: [
        {"title": f"{q} article {i}", "url": f"https://site{i}.com/a", "source": f"site{i}.com",
         "date": "2026-12-15", "snippet": "snippet text"} for i in range(8)])
    monkeypatch.setattr(tools, "_download", lambda url: "<p>" + "AI agents are being deployed widely. " * 5 + "</p>")
    llm = FakeLLM()
    set_llm_override(llm)
    yield llm
    set_llm_override(None)


def test_autonomous_end_to_end_with_self_revision(fakes):
    state = run_newsletter_agent(mode="autonomous")
    assert state["status"] == "sent"
    assert fakes.calls.count("write") == 2            # critic scored 5 first → one revision
    assert fakes.calls.count("critique") == 2
    assert 5 <= len(state["draft"]["items"]) <= 7
    assert all(i["url"].startswith("https://site") for i in state["draft"]["items"])   # URLs come from search
    assert "<html" in state["html"] and state["markdown"].startswith("# ")
    from pathlib import Path
    assert Path(state["result"]["html_path"]).exists()


def test_human_in_the_loop_revise_then_approve(fakes):
    first = run_newsletter_agent(mode="human")
    assert first["status"] == "awaiting_review"       # paused, nothing sent
    decisions = iter([{"action": "revise", "feedback": "shorter intro"}, {"action": "approve"}])
    state = run_newsletter_agent(mode="human", review_callback=lambda p: next(decisions))
    assert state["status"] == "sent"
    assert fakes.calls.count("write") >= 3            # includes the human-requested rewrite


def test_human_reject_sends_nothing():
    state = run_newsletter_agent(mode="human", review_callback=lambda p: {"action": "reject"})
    assert state["status"] == "rejected"
    assert "result" not in state