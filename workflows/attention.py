# -*- coding: utf-8 -*-
"""按冻结协议生成省份—年份注意力数据库与关键词证据表。"""
from pathlib import Path
import pandas as pd

from workflows.cleaning import compute_metrics

PANEL_COLS = ["province", "year", "keyword_hits", "effective_char_count", "attention_per_10k",
              "mentioned", "sentence_count", "topic_sentence_count", "topic_sentence_share",
              "protocol_version", "doc_sha256"]
CENTRAL_COLS = ["region", "year", "keyword_hits", "effective_char_count", "attention_per_10k",
                "mentioned", "sentence_count", "topic_sentence_count", "topic_sentence_share",
                "protocol_version", "doc_sha256"]
EVIDENCE_COLS = ["doc_id", "province", "year", "keyword", "hit_count", "evidence_sentences",
                 "file_name", "doc_sha256", "protocol_version", "sentence_matches", "is_truncated"]


def _write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def run_attention(protocol, project_root):
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    manifest_path = processed_dir / "corpus_manifest.csv"
    warnings, errors = [], []
    if not manifest_path.exists():
        return {"status": "error", "inputs": [str(manifest_path)], "outputs": [],
                "warnings": [], "errors": ["未找到 corpus_manifest.csv，请先运行语料检查"], "can_continue": False}

    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    keywords = list(protocol["keywords"])
    protocol_version = protocol["protocol_version"]
    delimiters = "".join(protocol.get("sentences", {}).get("delimiters", ["。", "！", "？", "；", ";", "!", "?"]))

    valid = manifest[(manifest["parse_status"] == "ok") &
                     (manifest["include_status"].isin(["included", "excluded_central"]))]
    province_rows, central_rows, evidence_rows = [], [], []

    for _, r in valid.iterrows():
        rel = r["relative_path"]
        if not rel:
            continue
        fp = root / rel
        if not fp.exists():
            warnings.append(f"文件不存在：{rel}")
            continue
        raw = fp.read_text(encoding="utf-8", errors="ignore") if fp.suffix.lower() != ".docx" else None
        if raw is None:
            try:
                from docx import Document
                raw = "\n".join(p.text for p in Document(str(fp)).paragraphs)
            except Exception as e:
                warnings.append(f"读取失败：{rel} ({e})")
                continue
        m = compute_metrics(raw, keywords, protocol_version, delimiters)
        year = int(r["year"])
        base = {
            "year": year,
            "keyword_hits": int(m["keyword_hits"]),
            "effective_char_count": int(m["effective_char_count"]),
            "attention_per_10k": m["attention_per_10k"],
            "mentioned": int(m["mentioned"]),
            "sentence_count": int(m["sentence_count"]),
            "topic_sentence_count": int(m["topic_sentence_count"]),
            "topic_sentence_share": m["topic_sentence_share"],
            "protocol_version": protocol_version,
            "doc_sha256": r["file_sha256"],
        }
        if r["include_status"] == "included":
            province_rows.append({"province": r["region"], **base})
            prov_label = r["region"]
        else:
            central_rows.append({"region": r["region"], **base})
            prov_label = r["region"]
        for kw, cnt in m["per_keyword"].items():
            if cnt > 0:
                ev = m["evidence"].get(kw, [])
                meta = (m.get("evidence_meta") or {}).get(kw, {})
                evidence_rows.append({
                    "doc_id": r["doc_id"], "province": prov_label, "year": year, "keyword": kw,
                    "hit_count": int(cnt), "evidence_sentences": " || ".join(ev),
                    "file_name": r["file_name"], "doc_sha256": r["file_sha256"],
                    "protocol_version": protocol_version,
                    "sentence_matches": int(meta.get("sentence_matches", len(ev))),
                    "is_truncated": bool(meta.get("is_truncated", False)),
                })

    panel = pd.DataFrame(province_rows, columns=PANEL_COLS).sort_values(["province", "year"], kind="mergesort")
    central = pd.DataFrame(central_rows, columns=CENTRAL_COLS).sort_values(["region", "year"], kind="mergesort")
    evidence = pd.DataFrame(evidence_rows, columns=EVIDENCE_COLS).sort_values(
        ["province", "year", "keyword"], kind="mergesort")

    panel_path = processed_dir / "province_year_attention.csv"
    central_path = processed_dir / "central_attention.csv"
    evidence_path = processed_dir / "keyword_evidence.csv"
    _write_csv(panel, panel_path)
    _write_csv(central, central_path)
    _write_csv(evidence, evidence_path)

    if len(panel) == 0:
        errors.append("省份—年份面板为空")
    status = "ok" if not errors else "error"
    if warnings or len(valid) == 0:
        status = "warning" if not errors else status
    return {
        "status": status,
        "inputs": [str(manifest_path)],
        "outputs": [str(panel_path), str(central_path), str(evidence_path)],
        "warnings": warnings,
        "errors": errors,
        "can_continue": len(panel) > 0,
        "counts": {"province_rows": len(panel), "central_rows": len(central),
                   "evidence_rows": len(evidence)},
    }
