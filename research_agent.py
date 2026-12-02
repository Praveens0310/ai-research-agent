"""
AI Research Agent — core logic.

Pipeline (the "no-code agent" idea, implemented in code):
    topic -> plan sub-queries -> web search (DuckDuckGo, no API key)
          -> fetch + clean top pages -> Wikipedia fallback
          -> summarise (LLM if OPENAI_API_KEY is set, else extractive)
          -> synthesise a structured Markdown report.

Works with NO API key: the no-key path uses frequency-based extractive
summarisation, so the report is always grounded in the retrieved text.
"""

from __future__ import annotations

import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable, Optional

import requests
from bs4 import BeautifulSoup

try:  # duckduckgo-search >= 8 renamed the package to ddgs
    from ddgs import DDGS
except ImportError:  # pragma: no cover
    from duckduckgo_search import DDGS

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

# Words that carry little meaning on their own — dropped when scoring sentences.
STOPWORDS = set(
    """
    a an the and or but if then else for of to in on at by with from as is are was were
    be been being it its this that these those there here what which who whom how when
    where why not no yes do does did have has had will would can could should may might
    must shall i you he she we they them his her their our your my me him us
    """.split()
)

DEPTH_CONFIG = {
    "quick": {"queries": 3, "results_per_query": 5, "max_pages": 3, "sentences": 4},
    "deep": {"queries": 5, "results_per_query": 8, "max_pages": 6, "sentences": 6},
}


@dataclass
class Source:
    title: str
    url: str
    snippet: str = ""
    text: str = ""  # full fetched page text (may be empty if fetch failed)


@dataclass
class ResearchReport:
    topic: str
    depth: str
    generated_at: str
    overview: str
    key_findings: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    mode: str = "extractive"  # or "llm"

    def to_markdown(self) -> str:
        lines = [
            f"# Research Report: {self.topic}",
            "",
            f"_Generated {self.generated_at} · Depth: {self.depth} · Mode: {self.mode}_",
            "",
            "## Overview",
            "",
            self.overview,
            "",
            "## Key Findings",
            "",
        ]
        for i, finding in enumerate(self.key_findings, 1):
            lines.append(f"{i}. {finding}")
        lines += ["", "## Sources", ""]
        for i, src in enumerate(self.sources, 1):
            lines.append(f"{i}. [{src.title}]({src.url})")
            if src.snippet:
                lines.append(f"   > {src.snippet}")
        lines += ["", "## Open Questions", ""]
        for q in self.open_questions:
            lines.append(f"- {q}")
        lines += ["", "---", "", "_Report produced by AI Research Agent — verify claims against the sources above before citing._"]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- planning

def plan_queries(topic: str, depth: str) -> list[str]:
    """Turn one topic into a small set of search queries, like a researcher would."""
    n = DEPTH_CONFIG[depth]["queries"]
    base = topic.strip()
    candidates = [
        base,
        f"{base} latest developments 2026",
        f"{base} benefits and challenges",
        f"{base} examples use cases",
        f"{base} future outlook trends",
    ]
    return candidates[:n]


# ---------------------------------------------------------------- searching

def _search_ddg_html(query: str, max_results: int = 5) -> list[Source]:
    """Fallback: scrape the lightweight DuckDuckGo HTML endpoint."""
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        results: list[Source] = []
        for block in soup.select(".result")[:max_results]:
            link = block.select_one(".result__a")
            snippet = block.select_one(".result__snippet")
            if not link:
                continue
            url = link.get("href", "").strip()
            # html endpoint wraps links in a redirect: ?uddg=<urlencoded target>
            if "uddg=" in url:
                url = requests.utils.unquote(url.split("uddg=", 1)[1])
            if url.startswith("//"):
                url = "https:" + url
            results.append(Source(
                title=link.get_text(strip=True),
                url=url,
                snippet=_clean_snippet(snippet.get_text(" ", strip=True)) if snippet else "",
            ))
        return results
    except Exception as exc:
        print(f"[search] DDG HTML fallback failed: {exc}")
        return []


def search_web(query: str, max_results: int = 5) -> list[Source]:
    """Search DuckDuckGo (no API key). Returns deduplicated results."""
    results: list[Source] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                url = (r.get("href") or "").strip()
                if not url:
                    continue
                results.append(
                    Source(
                        title=(r.get("title") or url).strip(),
                        url=url,
                        snippet=_clean_snippet(r.get("body") or ""),
                    )
                )
    except Exception as exc:  # network / rate-limit / DDG hiccup
        print(f"[search] DuckDuckGo failed for {query!r}: {exc}")
    if not results:
        results = _search_ddg_html(query, max_results)
    return results


def wikipedia_summary(topic: str) -> Optional[Source]:
    """Fallback source: the Wikipedia summary for the topic (or its search hit)."""
    api = "https://en.wikipedia.org/w/api.php"
    try:
        resp = requests.get(
            api,
            params={"action": "query", "list": "search", "srsearch": topic,
                    "format": "json", "srlimit": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        resp.raise_for_status()
        hits = resp.json().get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0]["title"]
        page = requests.get(
            "https://en.wikipedia.org/api/rest_v1/page/summary/" + requests.utils.quote(title),
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        page.raise_for_status()
        data = page.json()
        return Source(
            title=data.get("title", title),
            url=data.get("content_urls", {}).get("desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{title}"),
            snippet=data.get("extract", "")[:400],
            text=data.get("extract", ""),
        )
    except Exception as exc:
        print(f"[search] Wikipedia fallback failed: {exc}")
        return None


def fetch_page(url: str, timeout: int = 15) -> str:
    """Fetch a page and return its readable text (paragraphs only)."""
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        text = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
        return re.sub(r"\s+", " ", text).strip()
    except Exception:
        return ""


def fetch_page_with_title(url: str, timeout: int = 15) -> tuple[str, str]:
    """Fetch a page; return (title, readable text). Title falls back to the URL."""
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else url
        title = re.sub(r"\s+", " ", title).strip() or url
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        text = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
        return title, re.sub(r"\s+", " ", text).strip()
    except Exception:
        return url, ""


# ------------------------------------------------------- extractive summary

BOILERPLATE = (
    "read more", "view profile", "visit site", "click here", "subscribe",
    "cookie", "sign up", "log in", "all rights reserved", "min read",
)

def _clean_snippet(text: str) -> str:
    """Strip search-result artefacts: leading date, trailing '…Read more'."""
    text = re.sub(
        r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},\s+\d{4}\s*[·•]\s*",
        "", text.strip(),
    )
    text = re.sub(r"^\d+\s+(days?|hours?|weeks?|months?)\s+ago\s*[·•]\s*", "", text)
    text = re.sub(r"\s*…\s*(Read more)?\s*$", "", text)
    return text.strip()


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    clean: list[str] = []
    for s in sentences:
        s = s.strip()
        if not (40 < len(s) < 400):
            continue
        if s.endswith("?"):  # headings / FAQ questions are not findings
            continue
        low = s.lower()
        if any(b in low for b in BOILERPLATE):
            continue
        if len(s.split()) < 8:  # too short to carry a finding
            continue
        if "…" in s or s.lower().startswith("explore "):
            continue
        if len(re.findall(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b", s)) >= 2:
            continue  # nav/date lists, not prose
        clean.append(s)
    return clean


def _score_sentences(sentences: list[str], boost: set[str] | None = None) -> list[str]:
    words = re.findall(r"[a-z]{3,}", " ".join(sentences).lower())
    freq = Counter(w for w in words if w not in STOPWORDS)
    if not freq:
        return sentences
    scored = []
    for s in sentences:
        tokens = [w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOPWORDS]
        score = sum(freq[w] for w in tokens) / max(len(tokens), 1)
        if boost:
            score += 2.0 * sum(1 for w in tokens if w in boost)
        scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored]


def extractive_summary(text: str, n_sentences: int = 4, boost: set[str] | None = None) -> str:
    """Pick the most representative sentences — no LLM needed."""
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    ranked = _score_sentences(sentences, boost)
    # keep the top sentences in their original order for readability
    picked = set(ranked[:n_sentences])
    return " ".join(s for s in sentences if s in picked)


def extract_key_findings(sources: list[Source], n: int = 6, boost: set[str] | None = None) -> list[str]:
    """One headline finding per source (its best sentence), deduped."""
    findings: list[str] = []
    seen: set[str] = set()
    for src in sources:
        text = src.text or _clean_snippet(src.snippet)
        if not text:
            continue
        summary = extractive_summary(text, n_sentences=1, boost=boost)
        if summary and summary.lower() not in seen:
            seen.add(summary.lower())
            findings.append(summary)
        if len(findings) >= n:
            break
    return findings


def extract_open_questions(topic: str, findings: list[str]) -> list[str]:
    base = topic.strip().rstrip("?")
    questions = [
        f"What are the measurable results of {base} in real deployments so far?",
        f"What are the main risks or limitations of {base} that practitioners report?",
        f"How is {base} expected to change over the next 12–24 months?",
        f"Which tools, vendors or approaches lead in {base} today, and how do they compare?",
    ]
    return questions


# ------------------------------------------------------------- LLM (optional)

def llm_synthesise(topic: str, context: str) -> Optional[dict]:
    """Use OpenAI (if OPENAI_API_KEY is set) to write the overview + findings.

    Returns {"overview": str, "key_findings": [...]} or None on any failure.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                         temperature=0.2, api_key=api_key)
        prompt = (
            f"You are a research analyst. Using ONLY the sources below, write:\n"
            f"1) a 3-4 sentence Overview of the topic '{topic}'\n"
            f"2) 5-7 Key Findings, one sentence each, each grounded in the sources.\n"
            f"Do not invent facts. If the sources are thin, say so.\n\nSOURCES:\n{context[:12000]}"
        )
        out = llm.invoke(prompt).content
        parts = out.split("Key Findings")
        overview = re.sub(r"^1\)\s*Overview[:\s]*", "", parts[0], flags=re.I).strip()
        findings = re.findall(r"(?:^|\n)\s*(?:\d+[.)]\s*|[-•]\s*)(.+)", parts[1] if len(parts) > 1 else "")
        findings = [f.strip() for f in findings if len(f.strip()) > 20][:7]
        if not overview or not findings:
            return None
        return {"overview": overview, "key_findings": findings}
    except Exception as exc:
        print(f"[llm] synthesis failed, falling back to extractive: {exc}")
        return None


# ------------------------------------------------------------------- agent

def run_research(
    topic: str,
    depth: str = "quick",
    progress: Optional[Callable[[str], None]] = None,
    urls: Optional[list[str]] = None,
) -> ResearchReport:
    """Run the full research pipeline for a topic. Returns a structured report.

    If `urls` is given, research those pages directly instead of searching
    (useful when you already have the sources, or search is unavailable).
    """
    if depth not in DEPTH_CONFIG:
        depth = "quick"
    cfg = DEPTH_CONFIG[depth]
    log = progress or (lambda msg: print(f"  {msg}"))

    sources: list[Source] = []
    if urls:
        log(f"Using {len(urls)} supplied source URL(s) — skipping web search")
        for url in urls:
            title, text = fetch_page_with_title(url)
            sources.append(Source(title=title, url=url, text=text))
            time.sleep(0.3)
        sources = [s for s in sources if s.text or s.snippet]
        if not sources:
            log("None of the supplied URLs could be fetched")
            return ResearchReport(
                topic=topic, depth=depth,
                generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                overview=f"No content could be fetched for '{topic}' from the supplied URLs.",
                sources=[], mode="extractive",
            )
    else:
        log(f"Planning sub-queries for: {topic}")
        queries = plan_queries(topic, depth)

        seen_urls: set[str] = set()
        for q in queries:
            log(f"Searching: {q}")
            for src in search_web(q, cfg["results_per_query"]):
                if src.url not in seen_urls:
                    seen_urls.add(src.url)
                    sources.append(src)
            time.sleep(0.5)  # be polite to DuckDuckGo

        if len(sources) < 3:
            log("Few web results — trying Wikipedia fallback")
            wiki = wikipedia_summary(topic)
            if wiki and wiki.url not in seen_urls:
                sources.append(wiki)

        # Relevance filter: rank results by how many distinctive topic words
        # (excluding the ultra-generic "ai") appear in title + snippet, and keep
        # the best tier. Generic homepages ("What is AI?") fall out this way.
        topic_words = {w for w in re.findall(r"[a-z]{3,}", topic.lower())
                       if w not in STOPWORDS and w != "ai"}
        if topic_words and len(sources) > 1:
            def _rel(src: Source) -> int:
                hay = set(re.findall(r"[a-z]{3,}", (src.title + " " + src.snippet).lower()))
                return len(topic_words & hay)
            scored = sorted(sources, key=_rel, reverse=True)
            best = _rel(scored[0])
            keep = [s for s in scored if _rel(s) >= max(2, best)] if best >= 2 else \
                   [s for s in scored if _rel(s) >= 1] if best >= 1 else scored
            dropped = len(sources) - len(keep)
            if dropped:
                log(f"Filtered out {dropped} off-topic result(s)")
            sources = keep

        log(f"Fetching {min(len(sources), cfg['max_pages'])} pages for full text")
        for src in sources[: cfg["max_pages"]]:
            if not src.text:
                src.text = fetch_page(src.url)
            time.sleep(0.3)

    corpus = "\n\n".join(
        f"[{s.title}] {s.text or s.snippet}" for s in sources if s.text or s.snippet
    )

    mode = "extractive"
    llm_result = llm_synthesise(topic, corpus)
    if llm_result:
        mode = "llm"
        overview = llm_result["overview"]
        findings = llm_result["key_findings"]
    else:
        log("No LLM key (or LLM failed) — using extractive summarisation")
        boost = {w for w in re.findall(r"[a-z]{3,}", topic.lower()) if w not in STOPWORDS}
        overview = extractive_summary(corpus, n_sentences=cfg["sentences"], boost=boost) or (
            f"No detailed sources were retrieved for '{topic}'. "
            "The sources below are the best matches found; try a more specific topic."
        )
        findings = extract_key_findings(sources, n=6, boost=boost)

    report = ResearchReport(
        topic=topic,
        depth=depth,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        overview=overview,
        key_findings=findings,
        sources=sources,
        open_questions=extract_open_questions(topic, findings),
        mode=mode,
    )
    log(f"Done — {len(sources)} sources, {len(findings)} findings")
    return report
