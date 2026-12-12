"""Protect keyword match semantics while skipping impossible regular expressions."""

from __future__ import annotations

import random
import re
from dataclasses import replace

from transcription.models import Segment, Transcript
from transcription.semantic import KeywordSemanticAnnotator


def _transcript(texts):
    return Transcript(
        "meeting.wav",
        "en",
        [Segment(i, i, i + 1, text, speaker={"id": "S"}) for i, text in enumerate(texts)],
    )


def _reference_matches(annotator, texts):
    """Search every literal with the original boundary and case rules."""
    expected = []
    groups = (
        ("escalation", annotator.escalation_keywords),
        ("churn_risk", annotator.churn_keywords),
        ("pricing", annotator.pricing_keywords),
    )
    for index, raw in enumerate(texts):
        text = raw.strip().lower()
        if not text:
            continue
        for risk, keywords in groups:
            for word in dict.fromkeys(keywords):
                if re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE):
                    expected.append({"risk": risk, "keyword": word, "segment_id": index})
    return expected


def test_order_boundaries_duplicates_unicode_and_custom_literals():
    annotator = KeywordSemanticAnnotator(
        escalation_keywords=("MANAGER", "manager", "Manager", "MANAGER", "ſales", "a+b"),
        churn_keywords=("Switch", "i", "I", "ı", "ſ", "kelvin", "K", "leave us"),
        pricing_keywords=("price", "price tag", "manager", "€", "", "s", "café", "a.b"),
    )
    words = [
        "manager",
        "submanager",
        "manager1",
        "_manager",
        "(MANAGER)",
        "ſales",
        "SALES",
        "ſwıtch",
        "switch",
        "ı",
        "İ",
        "s",
        "KELVIN",
        "k",
        "ııı",
        "prıce",
        "price tag",
        "x€x",
        "a+b",
        "a.b",
        "aab",
        "CAFE",
        "CAFÉ",
        "leave us",
        "日本語",
        "I’ll send a quote.",
        "",
    ]
    rng = random.Random(93)
    texts = words + [" ".join(rng.choices(words, k=rng.randrange(12))) for _ in range(500)]
    transcript = _transcript(texts)
    expected = _reference_matches(annotator, texts)
    for _ in range(2):
        result = annotator.annotate(transcript).annotations["semantic"]
        assert result["matches"] == expected
        assert result["keywords"] == sorted({item["keyword"] for item in expected})
        assert result["tags"] == result["risk_tags"] == ["churn_risk", "escalation", "pricing"]
        assert any(item["text"] == "I’ll send a quote." for item in result["actions"])


def test_only_possible_ascii_literals_reach_the_regex_engine():
    annotator = KeywordSemanticAnnotator()
    searches = []

    class Probe:
        def __init__(self, rule):
            self.rule = rule

        def search(self, text):
            searches.append(self.rule.keyword)
            return self.rule.pattern.search(text)

    annotator._keyword_rules = tuple(
        replace(rule, pattern=Probe(rule)) for rule in annotator._keyword_rules
    )
    texts = ["Here is the latest update on the project."] * 1000
    result = annotator.annotate(_transcript(texts)).annotations["semantic"]
    assert not searches and not result["keywords"]

    result = annotator.annotate(_transcript(["A costly PRICE!"])).annotations["semantic"]
    assert searches == ["price", "cost"]
    assert result["keywords"] == ["price"]


def test_custom_action_patterns_and_existing_records_keep_priority():
    patterns = (r"\bdue\s+today\b", r"due")
    annotator = KeywordSemanticAnnotator(action_patterns=patterns)
    transcript = _transcript(["Due today", "   ", "call the manager"])
    prior = {"risk": "escalation", "keyword": "manager", "segment_id": 2}
    transcript.annotations = {"semantic": {"matches": [prior], "tags": ["prior"]}}
    result = annotator.annotate(transcript).annotations["semantic"]
    assert result["matches"] == [prior]
    assert result["tags"] == ["escalation", "prior"]
    assert result["actions"] == [
        {"text": "Due today", "speaker_id": "S", "segment_ids": [0], "pattern": patterns[0]}
    ]
