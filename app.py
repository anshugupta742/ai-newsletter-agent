"""Streamlit front end for the Newsletter Agent."""
import uuid

import streamlit as st

from newsletter_agent import DEFAULT_GOAL, NODE_LABELS, stream_newsletter_agent
from newsletter_agent.llm import API_KEY_ENV, DEFAULT_MODELS

st.set_page_config(page_title="Newsletter Agent", page_icon="📰", layout="wide")


def show_html(html: str, height: int = 700):
    """Render the email preview. Newsletter HTML is Jinja-autoescaped, so it is safe to embed."""
    if hasattr(st, "iframe"):          # Streamlit >= 1.5x
        st.iframe(html, height=height)
    else:                              # older Streamlit
        import streamlit.components.v1 as components
        components.html(html, height=height, scrolling=True)


ss = st.session_state
for k, v in {"trace": [], "pending": None, "final": None, "thread_id": None, "mode": "autonomous", "error": None}.items():
    ss.setdefault(k, v)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("LLM provider", list(DEFAULT_MODELS), help="Gemini has a free tier; Ollama runs locally.")
    model = st.text_input("Model", DEFAULT_MODELS[provider])
    env_name = API_KEY_ENV[provider]
    api_key = st.text_input(f"{env_name or 'API key'} (optional if set in env/secrets)", type="password") if env_name else None
    mode_label = st.radio("Mode", ["Fully Autonomous", "Human-in-the-Loop"],
                          help="Human-in-the-Loop pauses before sending so you can approve, request changes, or reject.")
    st.caption("Search: DuckDuckGo News (no key). Set TAVILY_API_KEY to use Tavily instead.")

llm_config = {"provider": provider, "model": model, "api_key": api_key or None}
mode = "human" if mode_label.startswith("Human") else "autonomous"


def consume(events):
    """Run the agent generator, showing live progress and storing results in session state."""
    ss.pending, ss.error = None, None
    with st.status("Agent working…", expanded=True) as status:
        try:
            for ev in events:
                if ev["type"] == "node":
                    st.write(f"**{NODE_LABELS.get(ev['node'], ev['node'])}**")
                    for line in ev["update"].get("log", []):
                        st.write(f"&nbsp;&nbsp;↳ {line}")
                        ss.trace.append((ev["node"], line))
                elif ev["type"] == "interrupt":
                    ss.pending = ev["payload"]
                elif ev["type"] == "done":
                    ss.final = ev["state"]
            status.update(label="Paused for your review" if ss.pending else "Done", state="complete")
        except Exception as e:  # surface API-key / network problems nicely
            ss.error = f"{type(e).__name__}: {e}"
            status.update(label="Agent failed", state="error")


# ------------------------------------------------------------------ main
st.title("📰 Autonomous Newsletter Agent")
st.caption("LangGraph agent: plan → research → summarize → write → self-critique → (human review) → send")
goal = st.text_area("Goal", DEFAULT_GOAL, height=80)

if st.button("🚀 Run agent", type="primary"):
    ss.trace, ss.final, ss.pending = [], None, None
    ss.thread_id = uuid.uuid4().hex
    consume(stream_newsletter_agent(goal, mode, llm_config, ss.thread_id))
    st.rerun()

if ss.error:
    st.error(ss.error)

if ss.trace:
    with st.expander("🧠 Agent trace (reasoning steps & tool calls)", expanded=ss.final is None):
        for node, line in ss.trace:
            st.markdown(f"`{node}` — {line}")

# Human-in-the-loop review panel
if ss.pending:
    p = ss.pending
    st.subheader("🙋 Review before sending")
    st.info(f"**Subject:** {p['subject']}  \nCritic score: {p['critique'].get('overall', 'n/a')}/10")
    show_html(p["html"], 700)
    feedback = st.text_area("Feedback for the agent (used if you request changes)")
    c1, c2, c3 = st.columns(3)
    decision = None
    if c1.button("✅ Approve & send", use_container_width=True):
        decision = {"action": "approve"}
    if c2.button("✏️ Request changes", use_container_width=True):
        decision = {"action": "revise", "feedback": feedback}
    if c3.button("🛑 Reject", use_container_width=True):
        decision = {"action": "reject"}
    if decision:
        consume(stream_newsletter_agent(resume=decision, thread_id=ss.thread_id, llm_config=llm_config))
        st.rerun()

# Final result
elif ss.final and ss.final.get("status") == "sent":
    f = ss.final
    st.success(f"✅ Newsletter sent (simulated) to subscribers · saved in `{f['result']['folder']}`")
    st.markdown(f"**Subject:** {f['draft']['subject']}")
    t1, t2, t3 = st.tabs(["Preview", "Markdown", "Email envelope"])
    with t1:
        show_html(f["html"], 800)
    with t2:
        st.code(f["markdown"], language="markdown")
    with t3:
        st.json(f["result"]["envelope"])
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download HTML", f["html"], "newsletter.html", "text/html")
    d2.download_button("⬇️ Download Markdown", f["markdown"], "newsletter.md", "text/markdown")
elif ss.final and ss.final.get("status") == "rejected":
    st.warning("Newsletter rejected — nothing was sent.")