# -*- coding: utf-8 -*-
from workflows.cleaning import (clean_text, effective_char_count, match_keywords,
                                compute_metrics, split_sentences, normalize_for_matching)


def test_clean_text_and_effective_char_count():
    raw = "---\nsource: http://example.com\n---\n# 标题\n\n**人工智能**，发展！\n- 算力 2024\n"
    c = clean_text(raw)
    assert "http" not in c
    assert "#" not in c and "*" not in c
    # 标题(2) 人工智能(4) 发展(2) 算力(2) 2024(4) = 14
    assert effective_char_count(c) == 14


def test_keyword_matching_longest_and_normalization():
    text = "人工智能+ 和 新一代人工智能，以及 人工智能；ＡＩ芯片 ai芯片 AI芯片"
    kws = ["人工智能+", "新一代人工智能", "人工智能", "AI芯片"]
    counts, total = match_keywords(text, kws)
    assert counts["人工智能+"] == 1
    assert counts["新一代人工智能"] == 1
    assert counts["人工智能"] == 1
    assert counts["AI芯片"] == 3
    assert total == 6


def test_zero_hits_vs_missing_text():
    m = compute_metrics("今年推动产业转型升级。", ["人工智能"], "test")
    assert m["keyword_hits"] == 0
    assert m["mentioned"] == 0
    assert m["attention_per_10k"] == 0.0
    assert m["effective_char_count"] > 0


def test_attention_formula_manual():
    raw = "人工智能发展。人工智能应用。"
    m = compute_metrics(raw, ["人工智能"], "test")
    assert m["effective_char_count"] == 12
    assert m["keyword_hits"] == 2
    assert m["attention_per_10k"] == round(2 / 12 * 10000, 4)
    assert m["sentence_count"] == 2
    assert m["topic_sentence_count"] == 2
    assert m["topic_sentence_share"] == 1.0
    assert m["protocol_version"] == "test"


def test_split_sentences_and_evidence():
    raw = "推动人工智能发展。加快算力建设！其他内容。"
    m = compute_metrics(raw, ["人工智能", "算力"], "test")
    assert m["sentence_count"] == 3
    assert m["topic_sentence_count"] == 2
    assert m["evidence"]["人工智能"]
    assert "人工智能" in m["evidence"]["人工智能"][0]
    assert normalize_for_matching("ＡＩ") == "ai"
