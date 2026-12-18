"""Tools the agent can call: web search, article reader, newsletter renderer, email simulator."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from jinja2 import Environment, select_autoescape
from langchain_core.tools import tool

UA = {"User-Agent": "Mozilla/5.0 (compatible; NewsletterAgent/1.0)"}


# --------------------------------------------------------------------------- search
def _tavily(query: str, n: int, key: str) -> list[dict]:
    r = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "topic": "news", "days": 7, "max_results": n},
        timeout=20,
    )
    r.raise_for_status()
    return [
        {"title": x.get("title", ""), "url": x.get("url", ""),
         "source": urlparse(x.get("url", "")).netloc.removeprefix("www."),
         "date": (x.get("published_date") or "")[:10], "snippet": x.get("content", "")[:400]}
        for x in r.json().get("results", [])
    ]


def _ddg(query: str, n: int) -> list[dict]:
    from ddgs import DDGS
    out: list[dict] = []
    for timelimit in ("w", "m"):  # last week, then widen to last month
        try:
            rows = DDGS().news(query, max_results=n, timelimit=timelimit) or []
        except Exception:
            rows = []
        out = [
            {"title": x.get("title", ""), "url": x.get("url", ""), "source": x.get("source", ""),
             "date": (x.get("date") or "")[:10], "snippet": (x.get("body") or "")[:400]}
            for x in rows
        ]
        if out:
            break
    return out


def _search_backend(query: str, n: int) -> list[dict]:
    key = os.getenv("TAVILY_API_KEY")
    if key:
        try:
            res = _tavily(query, n, key)
            if res:
                return res
        except Exception:
            pass
    return _ddg(query, n)


@tool
def web_search(query: str, max_results: int = 8) -> list[dict]:
    """Search the web for recent news. Returns a list of {title, url, source, date, snippet}."""
    return _search_backend(query, max_results)


# --------------------------------------------------------------------------- reader
def _download(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=10)
    r.raise_for_status()
    return r.text


@tool
def fetch_article(url: str, max_chars: int = 3000) -> str:
    """Download a web page and return its main text (empty string on failure)."""
    try:
        soup = BeautifulSoup(_download(url), "html.parser")
        for t in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            t.decompose()
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(p for p in paras if len(p) > 40)
        return re.sub(r"\s+", " ", text)[:max_chars]
    except Exception:
        return ""


# --------------------------------------------------------------------------- renderer
_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ n.subject }}</title></head>
<body style="margin:0;padding:0;background:#f3f4f6;font-family:Arial,Helvetica,sans-serif;color:#1f2937;">
<span style="display:none;max-height:0;overflow:hidden;">{{ n.preheader }}</span>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:24px 12px;">
<table role="presentation" width="640" cellpadding="0" cellspacing="0" style="max-width:640px;width:100%;background:#ffffff;border-radius:10px;overflow:hidden;">
<tr><td style="background:#111827;color:#ffffff;padding:28px 32px;">
  <div style="font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#a5b4fc;">The Agent Report &middot; {{ n.week_of }}</div>
  <div style="font-size:26px;font-weight:bold;margin-top:8px;line-height:1.25;">{{ n.subject }}</div></td></tr>
<tr><td style="padding:28px 32px 8px 32px;font-size:16px;line-height:1.6;">{{ n.intro }}</td></tr>
{% for it in n["items"] %}
<tr><td style="padding:16px 32px;border-top:1px solid #e5e7eb;">
  <div style="font-size:12px;color:#6b7280;">{{ it.source }}{% if it.date %} &middot; {{ it.date }}{% endif %}</div>
  <div style="font-size:19px;font-weight:bold;margin:4px 0 8px 0;line-height:1.3;"><a href="{{ it.url }}" style="color:#4338ca;text-decoration:none;">{{ loop.index }}. {{ it.headline }}</a></div>
  <div style="font-size:15px;line-height:1.6;">{{ it.summary }}</div>
  {% if it.why_it_matters %}<div style="font-size:14px;line-height:1.5;margin-top:8px;color:#374151;background:#eef2ff;border-left:3px solid #6366f1;padding:8px 12px;"><strong>Why it matters:</strong> {{ it.why_it_matters }}</div>{% endif %}
</td></tr>
{% endfor %}
{% if n.takeaways %}<tr><td style="padding:20px 32px;border-top:1px solid #e5e7eb;">
  <div style="font-size:17px;font-weight:bold;margin-bottom:8px;">Key takeaways</div>
  <ul style="margin:0;padding-left:20px;font-size:15px;line-height:1.7;">{% for t in n.takeaways %}<li>{{ t }}</li>{% endfor %}</ul></td></tr>{% endif %}
<tr><td style="padding:16px 32px 28px 32px;font-size:15px;line-height:1.6;">{{ n.outro }}</td></tr>
<tr><td style="background:#f9fafb;padding:16px 32px;font-size:12px;color:#6b7280;">You are receiving this because you subscribed to The Agent Report. <a href="#" style="color:#6b7280;">Unsubscribe</a></td></tr>
</table></td></tr></table></body></html>"""

_jinja = Environment(autoescape=select_autoescape(default=True))


def _markdown(n: dict) -> str:
    lines = [f"# {n['subject']}", f"*The Agent Report · {n['week_of']}*", "", n["intro"], ""]
    for i, it in enumerate(n["items"], 1):
        lines += [f"## {i}. [{it['headline']}]({it['url']})",
                  f"*{it['source']}{' · ' + it['date'] if it.get('date') else ''}*", "", it["summary"], ""]
        if it.get("why_it_matters"):
            lines += [f"> **Why it matters:** {it['why_it_matters']}", ""]
    if n.get("takeaways"):
        lines += ["## Key takeaways", *[f"- {t}" for t in n["takeaways"]], ""]
    lines += [n["outro"], "", "---", "You are receiving this because you subscribed to The Agent Report."]
    return "\n".join(lines)


@tool
def render_newsletter(newsletter: dict) -> dict:
    """Render a structured newsletter dict into {'html': ..., 'markdown': ...}."""
    n = {**newsletter, "week_of": newsletter.get("week_of") or datetime.now().strftime("%b %d, %Y")}
    return {"html": _jinja.from_string(_HTML).render(n=n), "markdown": _markdown(n)}


# --------------------------------------------------------------------------- sender
@tool
def simulate_send(subject: str, html: str, markdown: str, recipients: list[str],
                  out_dir: str = "outputs") -> dict:
    """Simulate sending the email: print it and save html/markdown/email.json to disk."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = Path(out_dir) / f"newsletter_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "newsletter.html").write_text(html, encoding="utf-8")
    (folder / "newsletter.md").write_text(markdown, encoding="utf-8")
    envelope = {"from": "agent@example.com", "to": recipients, "subject": subject,
                "sent_at": datetime.now().isoformat(timespec="seconds"), "simulated": True}
    (folder / "email.json").write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    print(f"\n=== SIMULATED EMAIL ===\nTo: {len(recipients)} subscribers\nSubject: {subject}\nSaved to: {folder}\n")
    return {"folder": str(folder), "html_path": str(folder / "newsletter.html"),
            "markdown_path": str(folder / "newsletter.md"), "envelope": envelope}


def load_subscribers(path: str = "subscribers.json") -> list[str]:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return ["demo@example.com"]