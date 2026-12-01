"""Operator assistant: turns inspection findings into a grounded troubleshooting report.

A small LangGraph agent with three steps:

    plan      -> build one search query per finding (plus the operator's question, if any)
    retrieve  -> look up the matching sections of the troubleshooting knowledge base (kb/)
    write     -> draft the report from the findings and the retrieved text only

Retrieval is TF-IDF over knowledge-base sections, so it runs offline. The write step uses
an LLM when one is configured (any OpenAI-compatible endpoint, e.g. Ollama) and otherwise
assembles the report from the retrieved sections directly. Either way the report only
draws on the knowledge base and cites the file each recommendation came from.

Configure an LLM with:
    PRINTSIGHT_LLM_BASE_URL   e.g. http://localhost:11434/v1   (Ollama)
    PRINTSIGHT_LLM_MODEL      e.g. qwen2.5:3b
    PRINTSIGHT_LLM_API_KEY    optional
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_DIR = Path(__file__).parent / "kb"
TOPIC_WORDS = {
    "streak": "streak thin vertical line nozzle drum",
    "banding": "banding horizontal bands repeating period density",
    "spot": "spot blob void dust hickey debris",
    "misregistration": "misregistration colour fringe halo separation offset",
    "colour_drift": "colour drift too warm cool shift density calibration profile",
}


@dataclass
class Chunk:
    source: str          # kb file name
    topic: str           # file stem
    heading: str
    text: str


def load_kb(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks = []
    for f in sorted(kb_dir.glob("*.md")):
        title, body = "", f.read_text(encoding="utf-8")
        parts = re.split(r"^## ", body, flags=re.M)
        title = parts[0].strip().splitlines()[0].lstrip("# ").strip()
        intro = "\n".join(parts[0].strip().splitlines()[1:]).strip()
        chunks.append(Chunk(f.name, f.stem, title, f"{title}. {intro}"))
        for p in parts[1:]:
            head, _, text = p.partition("\n")
            chunks.append(Chunk(f.name, f.stem, f"{title}: {head.strip()}", f"{title}. {head}. {text.strip()}"))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks or load_kb()
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c.text for c in self.chunks])

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        scores = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        order = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def best_topic(self, query: str) -> str | None:
        """Topic with the highest summed score over its top sections."""
        totals: dict[str, float] = {}
        for c, s in self.search(query, k=6):
            totals[c.topic] = totals.get(c.topic, 0.0) + s
        return max(totals, key=totals.get) if totals else None


# ----------------------------------------------------------------- agent

class State(TypedDict, total=False):
    findings: dict
    question: str
    queries: list[str]
    topics: list[str]
    retrieved: list[dict]
    report: str
    used_llm: bool


SECTIONS = ("Likely causes", "What to check", "Typical fix")


def _finding_lines(f: dict) -> list[str]:
    lines = []
    for cls, info in f.get("defects", {}).items():
        extra = ""
        if cls == "banding" and info.get("period_mm"):
            extra = f", repeating every {info['period_mm']} mm"
        lines.append(f"{info['count']} x {cls}{extra}")
    c = f.get("colour", {})
    if c.get("verdict") and c["verdict"] != "within tolerance":
        lines.append(f"colour drift: median dE00 {c['median_dE00']} ({c['verdict']}), {c['likely_cause']}")
    return lines


def plan(state: State) -> State:
    f = state["findings"]
    queries = [f"{cls} {TOPIC_WORDS[cls]}" for cls in f.get("defects", {})]
    c = f.get("colour", {})
    if c.get("verdict") and c["verdict"] != "within tolerance":
        queries.append(f"colour drift {c.get('likely_cause', '')} {TOPIC_WORDS['colour_drift']}")
    if state.get("question"):
        queries.append(state["question"])
    return {"queries": queries}


def make_retrieve(retriever: Retriever):
    def retrieve(state: State) -> State:
        # One topic per query: the knowledge-base file that best matches it.
        topics: list[str] = []
        for q in state["queries"]:
            t = retriever.best_topic(q)
            if t and t not in topics:
                topics.append(t)
        # The full guidance for those topics, plus the best-matching sections overall.
        seen, out = set(), []
        for c in retriever.chunks:
            if c.topic in topics and any(c.heading.endswith(s) for s in SECTIONS):
                seen.add((c.source, c.heading))
                out.append({"source": c.source, "heading": c.heading, "text": c.text, "score": None})
        for q in state["queries"]:
            for chunk, score in retriever.search(q, k=3):
                key = (chunk.source, chunk.heading)
                if key not in seen:
                    seen.add(key)
                    out.append({"source": chunk.source, "heading": chunk.heading, "text": chunk.text,
                                "score": round(score, 3)})
        return {"topics": topics, "retrieved": out}
    return retrieve


def _llm(prompt: str) -> str | None:
    base = os.environ.get("PRINTSIGHT_LLM_BASE_URL")
    model = os.environ.get("PRINTSIGHT_LLM_MODEL")
    if not (base and model):
        return None
    import httpx

    r = httpx.post(f"{base.rstrip('/')}/chat/completions", timeout=60,
                   headers={"Authorization": f"Bearer {os.environ.get('PRINTSIGHT_LLM_API_KEY', 'none')}"},
                   json={"model": model, "temperature": 0.1,
                         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


SYSTEM = ("You are a print-quality assistant for press operators. Use ONLY the findings and the "
          "knowledge-base excerpts provided. For each problem give the likely cause, what to check, "
          "and the fix, and cite the source file in brackets, e.g. [banding.md]. If the excerpts do "
          "not cover something, say so instead of guessing. Be brief and practical.")


def _template(state: State) -> str:
    """Report assembled directly from the knowledge base (used when no LLM is configured)."""
    lines = _finding_lines(state["findings"])
    if not lines and not state.get("question"):
        return "No defects found and colour is within tolerance. The sheet matches the PDF."
    out = ["**Findings:** " + "; ".join(lines) if lines else "**Question:** " + state.get("question", "")]
    for topic in state.get("topics", []):
        items = [r for r in state["retrieved"] if r["source"] == f"{topic}.md" and r["score"] is None]
        if not items:
            continue
        out.append(f"\n### {items[0]['heading'].split(':')[0]} [{topic}.md]")
        for it in items:
            body = it["text"].split(". ", 2)[-1].strip()
            out.append(f"**{it['heading'].split(': ', 1)[-1]}**\n\n{body}")
    return "\n\n".join(out)


def write(state: State) -> State:
    prompt = (f"Findings: {json.dumps(_finding_lines(state['findings']))}\n"
              f"Operator question: {state.get('question') or '(none)'}\n\nKnowledge base excerpts:\n"
              + "\n\n".join(f"[{r['source']}] {r['heading']}\n{r['text']}" for r in state["retrieved"]))
    try:
        text = _llm(prompt)
    except Exception:
        text = None
    return {"report": text or _template(state), "used_llm": bool(text)}


def build_agent(retriever: Retriever | None = None):
    from langgraph.graph import END, StateGraph

    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("retrieve", make_retrieve(retriever or Retriever()))
    g.add_node("write", write)
    g.set_entry_point("plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "write")
    g.add_edge("write", END)
    return g.compile()


def advise(findings: dict, question: str = "", agent=None) -> State:
    return (agent or build_agent()).invoke({"findings": findings, "question": question})
