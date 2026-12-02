#!/usr/bin/env python3
"""AI Research Agent — command-line interface.

Usage:
    python main.py --topic "AI agents in data analytics 2026" --depth quick
    python main.py --topic "Quantum computing" --depth deep --output report.md
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from research_agent import run_research  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AI Research Agent — search the web and synthesise a sourced report."
    )
    parser.add_argument("--topic", required=True, help="Research topic, e.g. 'AI agents in data analytics 2026'")
    parser.add_argument("--depth", choices=["quick", "deep"], default="quick",
                        help="quick = 3 queries, 3 pages; deep = 5 queries, 6 pages")
    parser.add_argument("--output", default=None,
                        help="Output Markdown file (default: reports/<slug>.md)")
    parser.add_argument("--urls", nargs="*", default=None,
                        help="Research these source URLs directly instead of searching")
    args = parser.parse_args()

    print(f"🔍 Researching: {args.topic}  (depth: {args.depth})")
    report = run_research(args.topic, args.depth,
                          progress=lambda m: print(f"  → {m}"), urls=args.urls)

    slug = "".join(c if c.isalnum() else "-" for c in args.topic.lower()).strip("-")[:60]
    out_path = args.output or os.path.join("reports", f"{slug}.md")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(report.to_markdown())

    print(f"\n✅ Report saved to {out_path}")
    print(f"   Sources: {len(report.sources)}  |  Findings: {len(report.key_findings)}  |  Mode: {report.mode}")
    print(f"   Words: {len(report.to_markdown().split())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
