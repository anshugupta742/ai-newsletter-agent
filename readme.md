# 📰 Autonomous Newsletter Agent

A single LangGraph agent that takes a plain-English goal, researches the latest AI-agent news,
summarizes the top stories, writes an HTML/Markdown newsletter, critiques and improves its own draft,
and "sends" it (saved to disk + printed). Toggle between **Fully Autonomous** and **Human-in-the-Loop**.

**Live demo:** [https://ai-newsletter-agent-pvhjzjp3s2huhhqyzwjcon.streamlit.app](https://ai-newsletter-agent-pvhjzjp3s2huhhqyzwjcon.streamlit.app/) | **Repo:** [github.com/anshugupta742/ai-newsletter-agent](https://github.com/anshugupta742/ai-newsletter-agent)

```python
from newsletter_agent import run_newsletter_agent
run_newsletter_agent("Create a weekly newsletter on latest AI agent news and send it to our subscribers.")
```

## Architecture
```
START → plan → research → select → summarize → write → critique ─┬─(score < 8, ≤2 loops)→ write
                                                                  ├─(autonomous)──────────→ send → END
                                                                  └─(human mode)→ human_review ─┬─ revise → write
                                                                                                ├─ approve → send
                                                                                                └─ reject  → send(no-op) → END
```
| Stage | What the agent does |
|---|---|
| plan | LLM turns the goal into topic, audience, tone, 4 search queries |
| research | **Tool** `web_search` (DuckDuckGo News, or Tavily if key set) → dedupes candidates |
| select | LLM editor picks 5–7 best stories; **Tool** `fetch_article` reads each page |
| summarize | LLM summarizer: headline, summary, "why it matters" (grounded in fetched text only) |
| write | LLM writer → **Tool** `render_newsletter` (Jinja2 HTML email + Markdown) |
| critique | **Self-reflection**: LLM scores grounding/clarity/engagement/structure/subject + code checks; loops back to `write` if below threshold (max 2) |
| human_review | LangGraph `interrupt()` pauses for approve / request changes / reject (human mode only) |
| send | **Tool** `simulate_send` prints the email and saves `newsletter.html`, `.md`, `email.json` to `outputs/` |

Design choices: article URLs/sources/dates always come from search results, never from the LLM (no
hallucinated links); LLM output is JSON-parsed with one automatic repair retry; every node has a fallback.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add ONE key, e.g. GOOGLE_API_KEY (free tier at aistudio.google.com)
streamlit run app.py        # web UI
python main.py --mode human # or CLI (autonomous is default)
pytest                      # offline tests with a fake LLM
```
Switch provider with `LLM_PROVIDER=gemini|openai|anthropic|ollama` (or in the UI sidebar).

## Deploy (free) on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Go to share.streamlit.io → **New app** → pick the repo, main file `app.py`.
3. **Advanced settings → Secrets**: `GOOGLE_API_KEY = "your-key"` (and optionally `TAVILY_API_KEY`).
4. Deploy, then paste the URL at the top of this README.

## Project layout
```
app.py                    Streamlit front end
main.py                   CLI
newsletter_agent/agent.py LangGraph graph, nodes, run_newsletter_agent()
newsletter_agent/tools.py web_search, fetch_article, render_newsletter, simulate_send
newsletter_agent/prompts.py, llm.py
tests/test_agent.py       autonomous, human-approve and human-reject flows
```