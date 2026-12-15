# -*- coding: utf-8 -*-
"""确定性的文本清洗、有效字数、关键词匹配与句子切分。"""
import re
import unicodedata

DEFAULT_DELIMITERS = "。！？；;!?"


def strip_front_matter(raw: str) -> str:
    lines = raw.splitlines()
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                return "\n".join(lines[i + 1:])
    return raw


def clean_text(raw: str) -> str:
    """删除 YAML 头部、代码块、链接、URL、HTML 标签、Markdown 符号与空白。"""
    t = strip_front_matter(raw or "")
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    lines = []
    for line in t.splitlines():
        line = re.sub(r"^\s*[-*+]\s+", " ", line)
        lines.append(line)
    t = "\n".join(lines)
    t = re.sub(r"[#>*_`~]+", " ", t)
    t = re.sub(r"\s+", "", t)
    return t


def normalize_for_matching(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").lower()


def effective_char_count(cleaned_text: str) -> int:
    """有效正文字数：清洗后文本中 Unicode 字母、汉字、数字字符数量；不含标点/空白。"""
    return sum(1 for ch in cleaned_text if ch.isalnum())


def split_sentences(cleaned_text: str, delimiters: str = DEFAULT_DELIMITERS):
    if not cleaned_text:
        return []
    cls = re.escape(delimiters)
    parts = re.split(r"(?<=[" + cls + r"])", cleaned_text)
    return [s.strip() for s in parts if s and s.strip()]


def _keyword_pattern(keywords):
    """返回 (最长匹配正则, 归一化词->原词映射)。"""
    norm_to_orig = {}
    for kw in keywords:
        nk = normalize_for_matching(kw)
        if nk and nk not in norm_to_orig:
            norm_to_orig[nk] = kw
    if not norm_to_orig:
        return None, {}
    ordered = sorted(norm_to_orig.keys(), key=len, reverse=True)
    return re.compile("|".join(re.escape(k) for k in ordered)), norm_to_orig


def match_keywords(text: str, keywords):
    """最长匹配、非重叠计数。返回 (per_keyword_counts, total_hits)。"""
    norm = normalize_for_matching(text)
    pattern, norm_to_orig = _keyword_pattern(keywords)
    counts = {kw: 0 for kw in keywords}
    if pattern is None:
        return counts, 0
    total = 0
    for m in pattern.finditer(norm):
        orig = norm_to_orig[m.group(0)]
        counts[orig] = counts.get(orig, 0) + 1
        total += 1
    return counts, total


def keyword_sentences(sentences, keyword):
    nk = normalize_for_matching(keyword)
    if not nk:
        return []
    return [s for s in sentences if nk in normalize_for_matching(s)]


EVIDENCE_SENTENCE_LIMIT = 10
EVIDENCE_SENTENCE_CHARS = 500


def compute_metrics(raw: str, keywords, protocol_version: str, delimiters: str = DEFAULT_DELIMITERS):
    cleaned = clean_text(raw)
    eff = effective_char_count(cleaned)
    sents = split_sentences(cleaned, delimiters)
    counts, total = match_keywords(cleaned, keywords)
    pattern, norm_to_orig = _keyword_pattern(keywords)
    # 句子层面的匹配口径与词频计数一致：同一个最长匹配正则，不再用子串判断
    kw_sentences = {kw: [] for kw in keywords}
    kw_sentence_counts = {kw: 0 for kw in keywords}
    topic_sents = []
    if pattern is not None:
        for s in sents:
            hit_kws = []
            seen = set()
            for m in pattern.finditer(normalize_for_matching(s)):
                orig = norm_to_orig[m.group(0)]
                if orig not in seen:
                    seen.add(orig)
                    hit_kws.append(orig)
            if hit_kws:
                topic_sents.append(s)
                for kw in hit_kws:
                    kw_sentence_counts[kw] = kw_sentence_counts.get(kw, 0) + 1
                    if len(kw_sentences[kw]) < EVIDENCE_SENTENCE_LIMIT:
                        kw_sentences[kw].append(s[:EVIDENCE_SENTENCE_CHARS])
    sentence_count = len(sents)
    topic_sentence_count = len(topic_sents)
    attention = round(total / eff * 10000, 4) if eff > 0 else None
    share = round(topic_sentence_count / sentence_count, 6) if sentence_count else None
    evidence, evidence_meta = {}, {}
    for kw in keywords:
        if counts.get(kw, 0) > 0:
            evidence[kw] = kw_sentences.get(kw, [])
            n_sent = kw_sentence_counts.get(kw, 0)
            evidence_meta[kw] = {
                "sentence_matches": n_sent,
                "is_truncated": n_sent > EVIDENCE_SENTENCE_LIMIT,
            }
    return {
        "cleaned_text": cleaned,
        "effective_char_count": eff,
        "raw_char_count": len(raw or ""),
        "sentence_count": sentence_count,
        "topic_sentence_count": topic_sentence_count,
        "topic_sentence_share": share,
        "per_keyword": counts,
        "keyword_hits": total,
        "mentioned": 1 if total > 0 else 0,
        "attention_per_10k": attention,
        "evidence": evidence,
        "evidence_meta": evidence_meta,
        "protocol_version": protocol_version,
    }
