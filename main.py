"""CLI:  python main.py [--mode autonomous|human] [--goal "..."]"""
import argparse

from dotenv import load_dotenv

from newsletter_agent import DEFAULT_GOAL, NODE_LABELS, run_newsletter_agent

load_dotenv()


def log(ev):
    if ev["type"] == "node":
        print(f"\n{NODE_LABELS.get(ev['node'], ev['node'])}")
        for line in ev["update"].get("log", []):
            print(f"   ↳ {line}")


def ask_human(payload):
    print("\n" + "=" * 70 + f"\nSUBJECT: {payload['subject']}\n" + "=" * 70)
    print(payload["markdown"])
    choice = input("\n[a]pprove / [r]evise / [x] reject > ").strip().lower()
    if choice.startswith("r"):
        return {"action": "revise", "feedback": input("Feedback: ")}
    return {"action": "reject"} if choice.startswith("x") else {"action": "approve"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", default=DEFAULT_GOAL)
    ap.add_argument("--mode", choices=["autonomous", "human"], default="autonomous")
    a = ap.parse_args()
    run_newsletter_agent(a.goal, a.mode, review_callback=ask_human if a.mode == "human" else None, on_event=log)