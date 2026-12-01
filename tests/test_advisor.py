import json
from pathlib import Path

import pytest

from printsight.advisor import Retriever, advise, load_kb

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_every_kb_file_has_the_three_sections():
    chunks = load_kb()
    for topic in {c.topic for c in chunks}:
        heads = {c.heading.split(": ", 1)[-1] for c in chunks if c.topic == topic}
        assert {"Likely causes", "What to check", "Typical fix"} <= heads, topic


@pytest.mark.parametrize("split,minimum", [("dev", 0.85), ("test", 0.85)])
def test_operator_questions_reach_the_right_topic(retriever, split, minimum):
    qs = json.loads((HERE / f"operator_queries_{split}.json").read_text())
    acc = sum(retriever.best_topic(q["q"]) == q["topic"] for q in qs) / len(qs)
    assert acc >= minimum


def test_report_cites_only_the_knowledge_base(retriever):
    findings = {"defects": {"streak": {"count": 2}},
                "colour": {"verdict": "out of tolerance", "median_dE00": 5.1, "likely_cause": "less cyan"}}
    state = advise(findings)
    assert state["topics"] == ["streak", "colour_drift"]
    assert "[streak.md]" in state["report"] and "[colour_drift.md]" in state["report"]
    assert not state["used_llm"]


def test_clean_page_report():
    state = advise({"defects": {}, "colour": {"verdict": "within tolerance"}})
    assert "matches the PDF" in state["report"]
