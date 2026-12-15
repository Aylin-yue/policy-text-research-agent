# -*- coding: utf-8 -*-
"""通用议题模式：任意政策文本 → 文档级主题测量 → 外部数据融合 → 描述对比 → 关联因素分析。"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from workflows.cleaning import clean_text, compute_metrics, effective_char_count
from workflows.ingest import MANIFEST_COLS, normalize_region, read_document, sha256_file


def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt

DOC_METRIC_COLS = ["doc_id", "file_name", "region", "year", "sample_group", "keyword_hits",
                   "effective_char_count", "topic_per_10k", "mentioned", "sentence_count",
                   "topic_sentence_count", "topic_sentence_share", "protocol_version", "doc_sha256"]
REGION_YEAR_COLS = ["region", "year", "n_docs", "keyword_hits", "effective_char_count", "topic_per_10k",
                    "mentioned", "sentence_count", "topic_sentence_count", "topic_sentence_share",
                    "protocol_version"]
EVIDENCE_COLS = ["doc_id", "region", "year", "sample_group", "keyword", "hit_count",
                 "evidence_sentences", "file_name", "doc_sha256", "protocol_version",
                 "sentence_matches", "is_truncated"]
METRIC_EXCLUDE = {"region", "year", "n_docs", "keyword_hits", "effective_char_count", "topic_per_10k",
                  "mentioned", "sentence_count", "topic_sentence_count", "topic_sentence_share",
                  "protocol_version", "sample_group", "doc_id", "doc_sha256"}

_NON_REGION_TOKENS = {"report", "reports", "text", "doc", "document", "policy", "readme",
                      "政府工作报告", "报告", "文本", "全文"}
_TEXT_COL_CANDIDATES = ["text", "content", "policy_text", "正文", "文本", "内容", "全文"]
_REGION_COL_CANDIDATES = ["region", "province", "地区", "省份", "省"]
_YEAR_COL_CANDIDATES = ["year", "年份"]
_ID_COL_CANDIDATES = ["doc_id", "title", "标题", "文件名"]


def _write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _display_path(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except Exception:
        return Path(path).name


def _read_table(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        last_err = None
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return pd.read_csv(path, encoding=enc)
            except Exception as e:
                last_err = e
        raise last_err
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"不支持的格式：{suffix}")


def _parse_generic_metadata(path: Path):
    stem = path.stem.strip()
    m = re.search(r"((?:19|20)\d{2})", stem)
    year = int(m.group(1)) if m else None
    region = ""
    if m:
        after = stem[m.end():].strip(" _-—.")
        before = stem[:m.start()].strip(" _-—.")
        cand = after or before
    else:
        cand = stem
    tokens = [t for t in re.split(r"[_\-—\s]+", cand) if t]
    for t in tokens:
        n = normalize_region(t)
        if n:
            region = n
            break
    if year is not None and not region:
        # 只在 token 形似行政区划名称时才兜底当作地区，避免把 "工作报告" 之类当地区
        for t in tokens:
            if t.lower() in _NON_REGION_TOKENS or not (2 <= len(t) <= 20):
                continue
            if normalize_region(t) or re.search(r"(省|市|自治区|自治州|地区|盟|县|区|州)$", t):
                region = t
                break
    return year, region


def _find_col(df, candidates):
    cols = {str(c).strip(): c for c in df.columns}
    lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _iter_csv_docs(path: Path):
    """把 CSV 中的一行当作一篇文本；支持 region/province、year、text/content/正文 列。"""
    df = _read_table(path)
    text_col = _find_col(df, _TEXT_COL_CANDIDATES)
    if text_col is None:
        obj_cols = [c for c in df.columns if df[c].dtype == object]
        text_col = obj_cols[0] if obj_cols else None
    if text_col is None:
        yield {"raw_text": "", "year": None, "region": "", "file_name": path.name, "row_label": path.stem,
               "parser": "csv_text", "parse_err": "CSV 中未找到文本列（text/content/正文）",
               "doc_hash": sha256_file(path)}
        return
    reg_col = _find_col(df, _REGION_COL_CANDIDATES)
    year_col = _find_col(df, _YEAR_COL_CANDIDATES)
    id_col = _find_col(df, _ID_COL_CANDIDATES)
    fy, fr = _parse_generic_metadata(path)
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        raw = "" if pd.isna(row[text_col]) else str(row[text_col])
        yr = None
        if year_col is not None and not pd.isna(row[year_col]):
            try:
                yr = int(float(row[year_col]))
            except Exception:
                yr = None
        reg = ""
        if reg_col is not None and not pd.isna(row[reg_col]):
            s = str(row[reg_col]).strip()
            reg = normalize_region(s) or s
        if yr is None:
            yr = fy
        if not reg:
            reg = fr
        label = str(row[id_col]) if id_col is not None and not pd.isna(row[id_col]) else f"{path.stem}_row{i}"
        yield {
            "raw_text": raw, "year": yr, "region": reg,
            "file_name": f"{path.name}#{i}" if id_col is None else path.name,
            "row_label": label, "parser": "csv_text", "parse_err": None,
            "doc_hash": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        }


def run_generic_ingest(protocol, project_root):
    root = Path(project_root).resolve()
    ingest_cfg = protocol["ingest"]
    corpus_dir = (root / ingest_cfg["corpus_dir"]).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    warnings, errors = [], []
    if not corpus_dir.is_dir():
        return {"status": "error", "inputs": [str(corpus_dir)], "outputs": [],
                "warnings": [], "errors": [f"语料目录不存在：{corpus_dir}"], "can_continue": False}

    patterns = ingest_cfg.get("file_patterns", ["*.md", "*.txt", "*.docx", "*.csv"])
    min_chars = int(ingest_cfg.get("min_effective_chars", 100))
    central_region = ((protocol.get("research_scope") or {}).get("central_region") or "").strip()
    files = []
    for pat in patterns:
        files.extend(corpus_dir.rglob(pat))
    files = sorted(set(str(p) for p in files if p.is_file()))

    rows = []
    counter = Counter()
    seen_hash = {}
    valid_docs = 0
    region_docs = 0
    central_docs = 0
    extract_dir = processed_dir / "extracted_texts"
    for fp in files:
        path = Path(fp)
        try:
            specs = list(_iter_csv_docs(path)) if path.suffix.lower() == ".csv" else None
        except Exception as e:
            specs = [{"raw_text": "", "year": None, "region": "", "file_name": path.name,
                      "row_label": path.stem, "parser": "unsupported", "parse_err": f"{type(e).__name__}: {e}",
                      "doc_hash": sha256_file(path)}]
        if specs is None:
            year0, region0 = _parse_generic_metadata(path)
            raw_text, parser, parse_err = read_document(path)
            specs = [{"raw_text": raw_text, "year": year0, "region": region0,
                      "file_name": path.name, "row_label": path.stem, "parser": parser,
                      "parse_err": parse_err, "doc_hash": sha256_file(path)}]

        for spec in specs:
            year, region = spec["year"], spec["region"]
            raw_text, parser, parse_err = spec["raw_text"], spec["parser"], spec["parse_err"]
            cleaned = clean_text(raw_text) if raw_text else ""
            eff = effective_char_count(cleaned)
            raw_len = len(raw_text or "")
            file_hash = spec["doc_hash"]

            base_id = f"{year}_{region}" if (year is not None and region) else spec["row_label"]
            counter[base_id] += 1
            doc_id = base_id if counter[base_id] == 1 else f"{base_id}_dup{counter[base_id]}"

            parse_status, include_status, issue_type, issue_message = "ok", "included", "", ""
            if parse_err:
                parse_status, include_status = "parse_error", "excluded_invalid"
                issue_type, issue_message = "parse_error", parse_err
            elif raw_len == 0 or eff == 0:
                parse_status, include_status = "empty", "excluded_invalid"
                issue_type, issue_message = "empty_text", "文件为空或无可计数字符"
            elif eff < min_chars:
                parse_status, include_status = "too_short", "excluded_invalid"
                issue_type, issue_message = "too_short", f"有效字数 {eff} < {min_chars}"
            elif file_hash in seen_hash:
                include_status = "excluded_duplicate"
                issue_type, issue_message = "duplicate_content", f"内容哈希与 {seen_hash[file_hash]} 相同"
            elif central_region and region == central_region:
                include_status = "excluded_central"
                issue_message = "中央/上级文本单独保存，不进入地区面板"
                seen_hash[file_hash] = spec["file_name"]
                central_docs += 1
                valid_docs += 1
            else:
                seen_hash[file_hash] = spec["file_name"]
                region_docs += 1
                valid_docs += 1

            # CSV 行文本写到临时文件，便于后续统一重读；普通文件直接指向原文件
            if path.suffix.lower() == ".csv" and not parse_err:
                extract_dir.mkdir(parents=True, exist_ok=True)
                safe = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", doc_id)[:80]
                extract_path = extract_dir / f"{safe}.txt"
                extract_path.write_text(raw_text or "", encoding="utf-8")
                rel_path = extract_path.relative_to(root).as_posix()
            else:
                rel_path = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)

            rows.append({
                "doc_id": doc_id, "region": region, "year": year if year is not None else "",
                "file_name": spec["file_name"], "relative_path": rel_path,
                "file_sha256": file_hash, "parser": parser, "raw_char_count": raw_len,
                "effective_char_count": eff, "parse_status": parse_status,
                "include_status": include_status, "issue_type": issue_type, "issue_message": issue_message,
            })

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLS)
    if len(manifest):
        manifest["year"] = manifest["year"].astype(str)
        manifest = manifest.sort_values(["year", "region", "file_name"], kind="mergesort").reset_index(drop=True)
    manifest_path = processed_dir / "corpus_manifest.csv"
    _write_csv(manifest, manifest_path)

    manual = manifest[manifest["include_status"].isin(
        ["excluded_invalid", "excluded_duplicate", "excluded_manual_review"])].copy() if len(manifest) else manifest
    manual_path = outputs_dir / "manual_review.csv"
    _write_csv(manual, manual_path)

    included = manifest[manifest["include_status"].isin(["included", "excluded_central"])] if len(manifest) else manifest
    with_year = int((included["year"].astype(str).str.strip() != "").sum()) if len(included) else 0
    with_region = int((included["region"].astype(str).str.strip() != "").sum()) if len(included) else 0
    issue_counts = manifest[manifest["issue_type"] != ""]["issue_type"].value_counts().to_dict() if len(manifest) else {}

    lines = [
        "# 数据质量报告", "",
        f"- 协议版本：{protocol.get('protocol_version', '')}",
        f"- 议题：{protocol.get('topic', {}).get('name', '')}",
        f"- 语料目录：`{_display_path(corpus_dir, root)}`",
        f"- 扫描文件数：{len(files)}；纳入分析文档：{valid_docs}（地区面板 {region_docs}，中央/上级单列 {central_docs}）；人工处理/剔除：{len(manual)}",
        f"- 带年份标签的文档：{with_year}；带地区标签的文档：{with_region}",
        f"- 问题统计：{issue_counts if issue_counts else '无'}", "",
        "## 异常与人工处理清单", "",
    ]
    if len(manual):
        lines += ["| doc_id | 地区 | 年份 | 文件 | parse_status | include_status | issue_type | issue_message |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in manual.iterrows():
            lines.append(f"| {r['doc_id']} | {r['region']} | {r['year']} | {r['file_name']} | "
                         f"{r['parse_status']} | {r['include_status']} | {r['issue_type']} | {r['issue_message']} |")
    else:
        lines.append("无。")
    lines += [
        "", "## 说明", "",
        "- 通用议题模式不强制文件名包含 `年份_地区`；无法识别的年份/地区留空，不猜测、不填 0。",
        "- 文件名或 CSV 列带 `年份/地区` 标签的文档会进入按年趋势、地区对比与地区—年份面板；没有标签的文档保留在文档级分析中。",
        "- 中央/上级文本（当前默认识别 `国务院`）单独保存，不进入地区排名、外部融合与关联模型。",
        "- 缺失语料不填 0；未命中的有效文档指标记为 0。",
        "- 支持导入 `.md/.txt/.docx` 文件；也支持 `.csv`（每行一篇，文本列名可为 `text/content/正文`，可选 `region/province`、`year` 列）。",
    ]
    report_path = outputs_dir / "data_quality_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    status = "ok" if valid_docs > 0 else "error"
    if valid_docs > 0 and len(manual):
        status = "warning"
    if valid_docs == 0:
        errors.append("没有可纳入分析的有效文档")
    return {
        "status": status,
        "inputs": [str(corpus_dir)],
        "outputs": [str(manifest_path), str(manual_path), str(report_path)],
        "warnings": warnings + ([f"存在 {len(manual)} 条异常/人工处理记录"] if len(manual) else []),
        "errors": errors,
        "can_continue": valid_docs > 0,
        "counts": {"files": len(files), "included_docs": valid_docs, "region_docs": region_docs,
                   "central_docs": central_docs, "manual_rows": len(manual),
                   "with_year": with_year, "with_region": with_region},
    }


def _aggregate_region_year(doc_df, protocol_version):
    if not len(doc_df):
        return pd.DataFrame(columns=REGION_YEAR_COLS)
    df = doc_df.copy()
    if "sample_group" in df.columns:
        df = df[df["sample_group"] != "central"]
    df["year_num"] = pd.to_numeric(df["year"], errors="coerce")
    df["region"] = df["region"].fillna("").astype(str).str.strip()
    sub = df[(df["region"] != "") & df["year_num"].notna()].copy()
    if not len(sub):
        return pd.DataFrame(columns=REGION_YEAR_COLS)
    sub["year"] = sub["year_num"].astype(int)
    g = sub.groupby(["region", "year"], as_index=False).agg(
        n_docs=("doc_id", "count"),
        keyword_hits=("keyword_hits", "sum"),
        effective_char_count=("effective_char_count", "sum"),
        mentioned=("mentioned", "max"),
        sentence_count=("sentence_count", "sum"),
        topic_sentence_count=("topic_sentence_count", "sum"),
    )
    g["topic_per_10k"] = (g["keyword_hits"] / g["effective_char_count"] * 10000).round(4)
    g["topic_sentence_share"] = (g["topic_sentence_count"] / g["sentence_count"]).round(6)
    g["protocol_version"] = protocol_version
    return g[REGION_YEAR_COLS].sort_values(["region", "year"], kind="mergesort").reset_index(drop=True)


def run_generic_metrics(protocol, project_root):
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    manifest_path = processed_dir / "corpus_manifest.csv"
    warnings, errors = [], []
    if not manifest_path.exists():
        return {"status": "error", "inputs": [str(manifest_path)], "outputs": [],
                "warnings": [], "errors": ["未找到 corpus_manifest.csv，请先运行语料检查"],
                "can_continue": False}

    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    keywords = list(protocol.get("keywords") or [])
    protocol_version = protocol.get("protocol_version", "")
    delimiters = "".join(protocol.get("sentences", {}).get("delimiters", ["。", "！", "？", "；", ";", "!", "?"]))

    valid = manifest[(manifest["parse_status"] == "ok") &
                     (manifest["include_status"].isin(["included", "excluded_central"]))]
    doc_rows, evidence_rows = [], []
    for _, r in valid.iterrows():
        rel = r["relative_path"]
        fp = Path(rel)
        if not fp.is_absolute():
            fp = root / fp
        if not fp.exists():
            warnings.append(f"文件不存在：{rel}")
            continue
        raw, _parser, parse_err = read_document(fp)
        if parse_err:
            warnings.append(f"读取失败：{rel} ({parse_err})")
            continue
        m = compute_metrics(raw, keywords, protocol_version, delimiters)
        year_str = str(r["year"]).strip()
        year_out = int(year_str) if year_str.isdigit() else ""
        sample_group = "central" if r["include_status"] == "excluded_central" else "region"
        doc_rows.append({
            "doc_id": r["doc_id"], "file_name": r["file_name"], "region": r["region"], "year": year_out,
            "sample_group": sample_group,
            "keyword_hits": int(m["keyword_hits"]),
            "effective_char_count": int(m["effective_char_count"]),
            "topic_per_10k": m["attention_per_10k"],
            "mentioned": int(m["mentioned"]),
            "sentence_count": int(m["sentence_count"]),
            "topic_sentence_count": int(m["topic_sentence_count"]),
            "topic_sentence_share": m["topic_sentence_share"],
            "protocol_version": protocol_version, "doc_sha256": r["file_sha256"],
        })
        for kw, cnt in m["per_keyword"].items():
            if cnt > 0:
                ev = m["evidence"].get(kw, [])
                meta = (m.get("evidence_meta") or {}).get(kw, {})
                evidence_rows.append({
                    "doc_id": r["doc_id"], "region": r["region"], "year": year_out,
                    "sample_group": sample_group, "keyword": kw, "hit_count": int(cnt),
                    "evidence_sentences": " || ".join(ev), "file_name": r["file_name"],
                    "doc_sha256": r["file_sha256"], "protocol_version": protocol_version,
                    "sentence_matches": int(meta.get("sentence_matches", len(ev))),
                    "is_truncated": bool(meta.get("is_truncated", False)),
                })

    doc_df = pd.DataFrame(doc_rows, columns=DOC_METRIC_COLS)
    if len(doc_df):
        doc_df = doc_df.sort_values(["sample_group", "region", "year", "file_name"], kind="mergesort").reset_index(drop=True)
    evidence = pd.DataFrame(evidence_rows, columns=EVIDENCE_COLS)
    if len(evidence):
        evidence = evidence.sort_values(["region", "year", "doc_id", "keyword"], kind="mergesort").reset_index(drop=True)
    region_year = _aggregate_region_year(doc_df, protocol_version)

    doc_path = processed_dir / "doc_metrics.csv"
    ry_path = processed_dir / "region_year_metrics.csv"
    ev_path = processed_dir / "topic_evidence.csv"
    _write_csv(doc_df, doc_path)
    _write_csv(region_year, ry_path)
    _write_csv(evidence, ev_path)

    if len(doc_df) == 0:
        errors.append("文档级测量结果为空")
    status = "ok" if not errors else "error"
    if warnings and not errors:
        status = "warning"
    return {
        "status": status,
        "inputs": [str(manifest_path)],
        "outputs": [str(doc_path), str(ry_path), str(ev_path)],
        "warnings": warnings,
        "errors": errors,
        "can_continue": len(doc_df) > 0,
        "counts": {"docs": len(doc_df),
                   "region_docs": int((doc_df["sample_group"] != "central").sum()) if len(doc_df) else 0,
                   "central_docs": int((doc_df["sample_group"] == "central").sum()) if len(doc_df) else 0,
                   "region_year_rows": len(region_year), "evidence_rows": len(evidence)},
    }


def run_generic_descriptive(protocol, project_root):
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    figures_dir = outputs_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt = _get_plt()
    doc_path = processed_dir / "doc_metrics.csv"
    ry_path = processed_dir / "region_year_metrics.csv"
    if not doc_path.exists():
        return {"status": "error", "inputs": [str(doc_path)], "outputs": [],
                "warnings": [], "errors": ["未找到 doc_metrics.csv，请先生产研究数据"],
                "can_continue": False}

    doc_all = pd.read_csv(doc_path)
    if not len(doc_all):
        return {"status": "error", "inputs": [str(doc_path)], "outputs": [],
                "warnings": [], "errors": ["doc_metrics.csv 为空"], "can_continue": False}
    if "sample_group" in doc_all.columns:
        doc_region = doc_all[doc_all["sample_group"] != "central"].copy()
        n_central = int((doc_all["sample_group"] == "central").sum())
    else:
        doc_region = doc_all.copy()
        n_central = 0
    doc = doc_region if len(doc_region) else doc_all.copy()
    doc["year_num"] = pd.to_numeric(doc["year"], errors="coerce")
    doc["region"] = doc["region"].fillna("").astype(str).str.strip()
    doc["topic_per_10k"] = pd.to_numeric(doc["topic_per_10k"], errors="coerce")
    outputs, warnings = [], []

    year_df = pd.DataFrame()
    if doc["year_num"].notna().any():
        tmp = doc[doc["year_num"].notna()].copy()
        tmp["year"] = tmp["year_num"].astype(int)
        year_df = tmp.groupby("year", as_index=False).agg(
            n_docs=("doc_id", "count"), mean=("topic_per_10k", "mean"),
            median=("topic_per_10k", "median"), min=("topic_per_10k", "min"),
            max=("topic_per_10k", "max"),
        )
        year_df["zero_count"] = tmp.groupby("year")["keyword_hits"].apply(lambda s: int((s == 0).sum())).values
        for c in ["mean", "median", "min", "max"]:
            year_df[c] = year_df[c].round(4)
        p = outputs_dir / "descriptive_by_year.csv"
        year_df.to_csv(p, index=False, encoding="utf-8-sig")
        outputs.append(str(p))

    ry = pd.read_csv(ry_path) if ry_path.exists() else pd.DataFrame()
    region_df = pd.DataFrame()
    region_year_rank = pd.DataFrame()
    if len(ry):
        ry = ry.copy()
        ry["year"] = pd.to_numeric(ry["year"], errors="coerce")
        ry = ry.dropna(subset=["year"])
        ry["year"] = ry["year"].astype(int)
        ry["topic_per_10k"] = pd.to_numeric(ry["topic_per_10k"], errors="coerce")
        if len(ry):
            ry["rank"] = ry.groupby("year")["topic_per_10k"].rank(ascending=False, method="min").astype(int)
            region_year_rank = ry.sort_values(["year", "rank", "region"], kind="mergesort").reset_index(drop=True)
            p = outputs_dir / "descriptive_by_region_year.csv"
            region_year_rank[["year", "region", "n_docs", "topic_per_10k", "rank"]].to_csv(
                p, index=False, encoding="utf-8-sig")
            outputs.append(str(p))
            pooled = outputs_dir / "descriptive_by_region.csv"
            if pooled.exists():
                pooled.unlink()
    if not len(region_year_rank) and (doc["region"] != "").any():
        # 没有年份标签时才做跨文档的地区汇总
        tmp = doc[doc["region"] != ""]
        region_df = tmp.groupby("region", as_index=False).agg(
            n_docs=("doc_id", "count"), mean=("topic_per_10k", "mean"),
            median=("topic_per_10k", "median"), min=("topic_per_10k", "min"),
            max=("topic_per_10k", "max"),
        )
        region_df["zero_count"] = tmp.groupby("region")["keyword_hits"].apply(lambda s: int((s == 0).sum())).values
        for c in ["mean", "median", "min", "max"]:
            region_df[c] = region_df[c].round(4)
        region_df = region_df.sort_values("mean", ascending=False, kind="mergesort").reset_index(drop=True)
        p = outputs_dir / "descriptive_by_region.csv"
        region_df.to_csv(p, index=False, encoding="utf-8-sig")
        outputs.append(str(p))

    top_docs = doc.sort_values("topic_per_10k", ascending=False, kind="mergesort").head(30).copy()
    top_docs["topic_per_10k"] = top_docs["topic_per_10k"].round(4)
    top_path = outputs_dir / "descriptive_top_docs.csv"
    top_cols = [c for c in ["doc_id", "region", "year", "topic_per_10k", "keyword_hits",
                            "effective_char_count", "file_name"] if c in top_docs.columns]
    top_docs[top_cols].to_csv(top_path, index=False, encoding="utf-8-sig")
    outputs.append(str(top_path))

    fig1 = figures_dir / "fig1_trend.png"
    if len(year_df):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(year_df["year"], year_df["mean"], marker="o", lw=2, label="均值")
        ax.plot(year_df["year"], year_df["median"], marker="s", lw=2, ls="--", label="中位数")
        ax.set_xlabel("年份")
        ax.set_ylabel("主题词密度（每万字）")
        ax.set_title(f"{protocol.get('topic', {}).get('name', '')}：年度均值与中位数")
        ax.legend()
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(fig1, dpi=160, bbox_inches="tight")
        plt.close()
        outputs.append(str(fig1))

    fig2 = figures_dir / "fig2_ranking.png"
    if len(region_year_rank):
        latest = int(region_year_rank["year"].max())
        show = region_year_rank[region_year_rank["year"] == latest].sort_values("topic_per_10k", ascending=True)
        fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(show) + 2)))
        ax.barh(show["region"], show["topic_per_10k"].astype(float), color="#1f5f8b")
        ax.set_xlabel("主题词密度（每万字）")
        ax.set_title(f"{protocol.get('topic', {}).get('name', '')}：{latest} 年各地区排序（同年内比较）")
        plt.tight_layout()
        plt.savefig(fig2, dpi=160, bbox_inches="tight")
        plt.close()
        outputs.append(str(fig2))
    elif len(region_df):
        show = region_df.head(20).sort_values("mean", ascending=True)
        fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(show) + 2)))
        ax.barh(show["region"], show["mean"], color="#1f5f8b")
        ax.set_xlabel("主题词密度均值（每万字）")
        ax.set_title(f"{protocol.get('topic', {}).get('name', '')}：各地区均值排序")
        plt.tight_layout()
        plt.savefig(fig2, dpi=160, bbox_inches="tight")
        plt.close()
        outputs.append(str(fig2))

    fig3 = figures_dir / "fig3_heatmap.png"
    if ry_path.exists():
        ry = pd.read_csv(ry_path)
        if len(ry) >= 2 and ry["region"].nunique() >= 1 and ry["year"].nunique() >= 1:
            heat = ry.pivot_table(index="region", columns="year", values="topic_per_10k", aggfunc="first")
            fig, ax = plt.subplots(figsize=(10, max(5, 0.4 * len(heat) + 2)))
            im = ax.imshow(heat.values.astype(float), aspect="auto", cmap="YlOrRd")
            ax.set_xticks(range(len(heat.columns)))
            ax.set_xticklabels([str(int(c)) for c in heat.columns], rotation=45)
            ax.set_yticks(range(len(heat.index)))
            ax.set_yticklabels(heat.index, fontsize=8)
            ax.set_title(f"{protocol.get('topic', {}).get('name', '')}：地区×年份热力图（每万字）")
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            plt.tight_layout()
            plt.savefig(fig3, dpi=160, bbox_inches="tight")
            plt.close()
            outputs.append(str(fig3))

    fig_docs = figures_dir / "fig_docs_top.png"
    show_docs = doc.sort_values("topic_per_10k", ascending=False, kind="mergesort").head(15).iloc[::-1]
    if len(show_docs):
        labels = show_docs["doc_id"].astype(str).tolist()
        fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(show_docs) + 2)))
        ax.barh(labels, show_docs["topic_per_10k"].astype(float), color="#3a7d44")
        ax.set_xlabel("主题词密度（每万字）")
        ax.set_title(f"{protocol.get('topic', {}).get('name', '')}：文档 Top 15")
        plt.tight_layout()
        plt.savefig(fig_docs, dpi=160, bbox_inches="tight")
        plt.close()
        outputs.append(str(fig_docs))

    n_docs = len(doc)
    overall_mean = round(float(doc["topic_per_10k"].mean()), 4)
    overall_median = round(float(doc["topic_per_10k"].median()), 4)
    zero_docs = int((doc["keyword_hits"] == 0).sum())
    n_year = int(doc["year_num"].notna().sum())
    n_region = int((doc["region"] != "").sum())
    topic = protocol.get("topic", {})
    lines = [
        "# 主题文本分析报告", "",
        f"- 协议版本：{protocol.get('protocol_version', '')}",
        f"- 议题名称：{topic.get('name', '')}",
        f"- 口径说明：{topic.get('definition', '') or '（未填写）'}",
        f"- 关键词（{len(protocol.get('keywords') or [])} 个）：" + "、".join(protocol.get("keywords") or []),
        f"- 纳入分析文档：{n_docs} 篇（地区文档）；中央/上级单列：{n_central} 篇（不进入地区统计与模型）",
        f"- 有年份标签：{n_year} 篇；有地区标签：{n_region} 篇",
        f"- 主指标：`topic_per_10k = keyword_hits / effective_char_count * 10000`（每万字有效正文的主题关键词命中次数）",
        f"- 总体（地区文档级）：均值 {overall_mean}；中位数 {overall_median}；零命中文档数 {zero_docs}", "",
    ]
    if len(year_df):
        lines += ["## 年度描述统计", "", "| 年份 | 文档数 | 均值 | 中位数 | 最小值 | 最大值 | 零命中文档数 |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in year_df.iterrows():
            lines.append(f"| {int(r['year'])} | {int(r['n_docs'])} | {r['mean']} | {r['median']} | "
                         f"{r['min']} | {r['max']} | {int(r['zero_count'])} |")
        lines.append("")
    if len(region_year_rank):
        lines += ["## 分年度地区差异（每年单独比较，不跨年合并）", "",
                  "| 年份 | 均值最高地区 | 最高值 | 均值最低地区 | 最低值 | 零命中地区数 |",
                  "|---|---|---|---|---|---|"]
        for y, g in region_year_rank.groupby("year"):
            g = g.sort_values("rank")
            top, bottom = g.iloc[0], g.iloc[-1]
            zero_n = int((g["topic_per_10k"] == 0).sum())
            lines.append(f"| {int(y)} | {top['region']} | {top['topic_per_10k']} | {bottom['region']} | "
                         f"{bottom['topic_per_10k']} | {zero_n} |")
        lines += ["", "> 地区比较只放在同一年内进行；没有把不同年份合并成“地区均值”。完整分年度排序见 `descriptive_by_region_year.csv`。", ""]
    elif len(region_df):
        lines += ["## 地区描述统计（文档没有年份标签时的汇总）", "", "| 地区 | 文档数 | 均值 | 中位数 | 最大值 | 零命中文档数 |",
                  "|---|---|---|---|---|---|"]
        for _, r in region_df.head(20).iterrows():
            lines.append(f"| {r['region']} | {int(r['n_docs'])} | {r['mean']} | {r['median']} | "
                         f"{r['max']} | {int(r['zero_count'])} |")
        lines.append("")
    lines += ["## 文档级 Top 10", "", "| 文档 | 地区 | 年份 | 每万字 | 命中次数 | 有效字数 |",
              "|---|---|---|---|---|---|"]
    for _, r in top_docs.head(10).iterrows():
        lines.append(f"| {r['doc_id']} | {r['region']} | {r.get('year', '')} | {r['topic_per_10k']} | "
                     f"{int(r['keyword_hits'])} | {int(r['effective_char_count'])} |")
    lines += [
        "", "## 说明", "",
        "- 以上仅报告样本均值、中位数、极值与零命中数量，不对趋势或地区差异作显著性/因果判断。",
        "- 关键词按最长匹配、非重叠计数；规则词表可能存在漏检或误收，具体解释由研究者结合原文完成。",
        "- 没有年份/地区标签的文档保留在文档级分析中，不猜测标签，也不填 0。",
        "- 如需分析差异的相关因素，请导入外部数据并运行“关联因素分析”。",
        "", "## 输出文件", "",
        "- `descriptive_by_year.csv`（年度统计）、`descriptive_by_region_year.csv`（分年度地区排序；无年份时为 `descriptive_by_region.csv`）、`descriptive_top_docs.csv`",
        "- `figures/fig1_trend.png`、`fig2_ranking.png`（最新年份内地区排序）、`fig3_heatmap.png`、`fig_docs_top.png`",
    ]
    report_path = outputs_dir / "descriptive_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    outputs.append(str(report_path))
    return {
        "status": "ok", "inputs": [str(doc_path)], "outputs": outputs,
        "warnings": warnings, "errors": [], "can_continue": True,
        "counts": {"docs": n_docs, "central_docs": n_central, "with_year": n_year, "with_region": n_region,
                   "year_rows": len(year_df), "region_year_rows": len(region_year_rank),
                   "region_rows": len(region_df)},
    }


def run_generic_external(protocol, project_root):
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    ext_dir = root / protocol["external_data"]["dir"]
    panel_path = processed_dir / "region_year_metrics.csv"
    ready_path = processed_dir / "analysis_ready_panel.csv"
    clean_path = processed_dir / "external_panel_clean.csv"
    report_path = outputs_dir / "external_merge_report.md"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    warnings, errors = [], []

    if not panel_path.exists():
        report_path.write_text("# 外部统计数据融合报告\n\n- 状态：等待地区—年份测量数据\n"
                               "- 请先完成“研究数据生产”，且文档带有年份/地区标签。\n", encoding="utf-8")
        return {"status": "error", "inputs": [str(panel_path)], "outputs": [str(report_path)],
                "warnings": [], "errors": ["未找到 region_year_metrics.csv，请先生产研究数据"],
                "can_continue": False}

    panel = pd.read_csv(panel_path)
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce")
    panel = panel.dropna(subset=["year"]).copy()
    panel["year"] = panel["year"].astype(int)
    panel["region"] = panel["region"].fillna("").astype(str).str.strip()
    if len(panel) == 0:
        report_path.write_text("# 外部统计数据融合报告\n\n- 状态：暂无带年份和地区标签的文档，无法建立地区—年份面板。\n"
                               "- 可将文件名写成 `2024_北京市.md`，或在 CSV 中提供 `region/province` 和 `year` 列后重新运行。\n",
                               encoding="utf-8")
        return {"status": "warning", "inputs": [str(panel_path)], "outputs": [str(report_path)],
                "warnings": ["没有带年份和地区标签的文档，跳过外部数据融合"], "errors": [],
                "can_continue": True, "counts": {"files": 0, "matched": 0, "external_rows": 0}}

    files = []
    if ext_dir.is_dir():
        for pat in protocol["external_data"].get("file_patterns", ["*.csv", "*.xlsx"]):
            files.extend(ext_dir.glob(pat))
    files = sorted(p for p in set(files) if p.is_file())

    if not files:
        for stale in (ready_path, clean_path):
            if stale.exists():
                stale.unlink()
        report_path.write_text(
            "# 外部统计数据融合报告\n\n"
            "- 状态：**等待外部数据**\n"
            f"- 目录：`{protocol['external_data']['dir']}`\n"
            "- 未找到 csv/xlsx 文件；可在“外部数据与关联分析”页上传，或一键复制内置省域宏观统计数据。\n"
            "- 未使用任何伪造数据；缺失不插值、不填 0。\n",
            encoding="utf-8")
        return {"status": "waiting_data", "inputs": [str(ext_dir), str(panel_path)],
                "outputs": [str(report_path)],
                "warnings": ["外部统计数据未提供（项目外部数据目录无 csv/xlsx）；跳过融合与关联因素分析"],
                "errors": [], "can_continue": True,
                "counts": {"files": 0, "matched": 0, "external_rows": 0}}

    cleaned_frames, file_notes, conflict_files = [], [], []
    for fp in files:
        try:
            df = _read_table(fp)
        except Exception as e:
            errors.append(f"读取失败：{fp.name} ({type(e).__name__}: {e})")
            continue
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "province" in df.columns and "region" not in df.columns:
            df = df.rename(columns={"province": "region"})
        missing_cols = [c for c in ["region", "year"] if c not in df.columns]
        if missing_cols:
            warnings.append(f"{fp.name} 缺少必需列 {missing_cols}（需要 province/region 与 year），已跳过")
            continue
        df = df.copy()
        df["region_raw"] = df["region"]
        df["region"] = df["region"].map(lambda x: normalize_region(x) or str(x).strip())
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        bad = df["year"].isna() | (df["region"].astype(str).str.strip() == "")
        if bad.any():
            warnings.append(f"{fp.name}：地区或年份无法识别 {int(bad.sum())} 行，已剔除")
        df = df[~bad].copy()
        df["year"] = df["year"].astype(int)
        dups = df.duplicated(subset=["region", "year"], keep=False)
        if dups.any():
            value_cols = [c for c in df.columns if c not in ("region", "year", "region_raw")]
            conflict_groups = 0
            for _, g in df[dups].groupby(["region", "year"], sort=False):
                if len(g) > 1:
                    norm = g[value_cols].apply(
                        lambda row: tuple("" if pd.isna(v) else str(v) for v in row), axis=1)
                    if norm.nunique(dropna=False) > 1:
                        conflict_groups += 1
            if conflict_groups:
                errors.append(
                    f"{fp.name}：{conflict_groups} 组 region-year 存在重复记录且变量值不一致，"
                    "请先修正文件后重试（本次未执行合并）")
                conflict_files.append(fp.name)
                continue
            warnings.append(f"{fp.name}：{int(dups.sum() - df[dups].groupby(['region', 'year']).ngroups)} 条 "
                            "region-year 重复记录（值一致）已去重")
        df = df[~df.duplicated(subset=["region", "year"], keep="first")].drop(columns=["region_raw"])
        cleaned_frames.append(df)
        file_notes.append((fp.name, len(df)))

    if conflict_files:
        # 主键冲突时阻断合并，并清掉上一次的旧融合结果，避免页面继续展示过期数据
        for stale in (ready_path, clean_path):
            if stale.exists():
                stale.unlink()
        report_path.write_text(
            "# 外部统计数据融合报告\n\n- 状态：**出错（未合并）**\n- "
            + "；".join(warnings + errors) + "\n", encoding="utf-8")
        return {"status": "error", "inputs": [str(p) for p in files], "outputs": [str(report_path)],
                "warnings": warnings, "errors": errors, "can_continue": False,
                "counts": {"files": len(files), "matched": 0, "external_rows": 0}}

    if not cleaned_frames:
        report_path.write_text("# 外部统计数据融合报告\n\n- 状态：未能读取有效外部数据\n- "
                               + "；".join(warnings + errors) + "\n", encoding="utf-8")
        return {"status": "error", "inputs": [str(p) for p in files], "outputs": [str(report_path)],
                "warnings": warnings, "errors": errors or ["没有可用的外部统计表"], "can_continue": True,
                "counts": {"files": len(files), "matched": 0, "external_rows": 0}}

    ext = None
    seen_cols = set()
    for df in cleaned_frames:
        if ext is None:
            ext = df
        else:
            overlap = [c for c in df.columns if c in seen_cols and c not in ("region", "year")]
            if overlap:
                warnings.append(f"多个外部文件包含同名列 {overlap}，后读入的文件列以 _dup 后缀保留，"
                                "这些列不参与关联分析")
            ext = ext.merge(df, on=["region", "year"], how="outer", suffixes=("", "_dup"))
        seen_cols.update(df.columns)
    ext = ext.sort_values(["region", "year"], kind="mergesort").reset_index(drop=True)

    merged = panel.merge(ext, on=["region", "year"], how="left", indicator=True)
    unmatched_ext = ext.merge(panel[["region", "year"]], on=["region", "year"], how="left", indicator=True)
    unmatched_ext = unmatched_ext[unmatched_ext["_merge"] == "left_only"].drop(columns=["_merge"])
    attention_without_ext = merged[merged["_merge"] == "left_only"][["region", "year"]].copy()
    merged = merged.drop(columns=["_merge"])
    matched_rows = int(len(merged) - len(attention_without_ext))

    _write_csv(ext, clean_path)
    _write_csv(merged, ready_path)
    if len(unmatched_ext):
        _write_csv(unmatched_ext, outputs_dir / "external_unmatched.csv")

    var_profile = []
    for c in [c for c in ext.columns if c not in ("region", "year") and not c.endswith("_dup")]:
        s = ext[c]
        is_num = pd.api.types.is_numeric_dtype(s)
        var_profile.append({
            "variable": c, "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
            "missing_rate": round(float(s.isna().mean()), 4),
            "min": None if not is_num or s.notna().sum() == 0 else float(s.min()),
            "max": None if not is_num or s.notna().sum() == 0 else float(s.max()),
        })
    prof_df = pd.DataFrame(var_profile) if var_profile else pd.DataFrame(
        columns=["variable", "dtype", "non_null", "missing_rate", "min", "max"])
    _write_csv(prof_df, outputs_dir / "external_variable_profile.csv")

    lines = [
        "# 外部统计数据融合报告", "",
        f"- 状态：{'ok' if not warnings else 'warning'}",
        f"- 外部文件：{', '.join(f'{n}({c}行)' for n, c in file_notes)}",
        f"- 外部数据行数：{len(ext)}；与地区—年份面板匹配：{matched_rows} 行",
        f"- 未匹配的外部记录：{len(unmatched_ext)} 行；没有外部数据的地区—年份：{len(attention_without_ext)} 行",
        "- 处理原则：未插值、未把缺失填 0、未自动缩尾、未自动删除异常年份。", "",
        "## 变量概况", "",
    ]
    if len(prof_df):
        lines += ["| 变量 | 类型 | 非空数 | 缺失率 | 最小值 | 最大值 |", "|---|---|---|---|---|---|"]
        for _, r in prof_df.iterrows():
            lines.append(f"| {r['variable']} | {r['dtype']} | {r['non_null']} | {r['missing_rate']} | {r['min']} | {r['max']} |")
    else:
        lines.append("无额外变量。")
    if warnings:
        lines += ["", "## 警告", ""] + [f"- {w}" for w in warnings]
    if errors:
        lines += ["", "## 错误", ""] + [f"- {e}" for e in errors]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    status = "ok" if not warnings and not errors else ("warning" if not errors else "error")
    return {
        "status": status,
        "inputs": [str(p) for p in files] + [str(panel_path)],
        "outputs": [str(ready_path), str(clean_path), str(report_path)],
        "warnings": warnings, "errors": errors, "can_continue": True,
        "counts": {"files": len(files), "external_rows": len(ext), "matched": matched_rows,
                   "unmatched_external": len(unmatched_ext),
                   "attention_without_external": len(attention_without_ext)},
    }


def _auto_select_predictors(df, candidates):
    kept = []
    for c in candidates:
        ok = True
        for k in kept:
            pair = df[[c, k]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) >= 3:
                r = pair[c].corr(pair[k])
                if pd.notna(r) and abs(r) > 0.98:
                    ok = False
                    break
        if ok:
            kept.append(c)
    return kept


def run_generic_association(protocol, project_root):
    """通用模式的探索性关联因素分析：相关表 + （如为面板）双向固定效应回归。"""
    from scipy import stats
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    outputs_dir.mkdir(parents=True, exist_ok=True)
    ready_path = processed_dir / "analysis_ready_panel.csv"
    report_path = outputs_dir / "association_results.md"
    outcome = "topic_per_10k"
    if not ready_path.exists():
        report_path.write_text(
            "# 关联因素分析\n\n- 状态：**等待外部统计数据**\n"
            "- 请先在“外部数据与关联分析”页导入外部数据（如 GDP、财政、研发等）并运行外部数据融合。\n"
            "- 未使用伪造数据；不会把统计关联写成因果结论。\n", encoding="utf-8")
        return {"status": "waiting_data", "inputs": [str(ready_path)], "outputs": [str(report_path)],
                "warnings": ["外部统计数据未就绪，关联因素分析未运行"], "errors": [],
                "can_continue": True, "counts": {"correlations": 0, "models_run": 0}}

    df = pd.read_csv(ready_path)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df[outcome] = pd.to_numeric(df[outcome], errors="coerce")
    candidates = []
    for c in df.columns:
        if c in METRIC_EXCLUDE or c == outcome or c.endswith("_dup"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum() >= 3 and df[c].nunique(dropna=True) >= 2:
            candidates.append(c)

    saved_file = processed_dir / "association_predictors.json"
    saved = []
    if saved_file.exists():
        try:
            saved = json.loads(saved_file.read_text(encoding="utf-8"))
        except Exception:
            saved = []
    predictors = [c for c in saved if c in candidates] if saved else _auto_select_predictors(df, candidates)
    if not predictors:
        predictors = _auto_select_predictors(df, candidates)

    warnings = []
    # 分年度相关表：每一年单独计算横截面相关，不跨年合并
    corr_rows = []
    years_avail = sorted(pd.to_numeric(df["year"], errors="coerce").dropna().astype(int).unique().tolist())
    for c in candidates:
        per_year = []
        for y in years_avail:
            sub = df[df["year"] == y][[outcome, c]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) >= 3 and sub[c].nunique() > 1 and sub[outcome].nunique() > 1:
                try:
                    r, p = stats.pearsonr(sub[c], sub[outcome])
                    per_year.append((int(y), float(r), float(p)))
                except Exception:
                    pass
        if per_year:
            rs = [x[1] for x in per_year]
            latest = per_year[-1]
            corr_rows.append({
                "variable": c, "n_years": len(per_year),
                "median_r": round(float(np.median(rs)), 4),
                "min_r": round(float(min(rs)), 4),
                "max_r": round(float(max(rs)), 4),
                "latest_year": latest[0],
                "latest_r": round(latest[1], 4),
                "latest_p": round(latest[2], 6),
            })
        else:
            corr_rows.append({"variable": c, "n_years": 0, "median_r": None, "min_r": None,
                              "max_r": None, "latest_year": None, "latest_r": None, "latest_p": None})
    corr_df = pd.DataFrame(corr_rows)
    corr_path = outputs_dir / "association_correlations.csv"
    _write_csv(corr_df, corr_path)

    # 面板/横截面回归
    model_table = pd.DataFrame()
    fit_summary = {}
    model_path = outputs_dir / "association_model.csv"
    if predictors:
        needed = [outcome, "region", "year"] + predictors
        sub = df.dropna(subset=[c for c in needed if c in df.columns]).copy() if all(c in df.columns for c in needed) else pd.DataFrame()
        if all(c in df.columns for c in needed):
            dropped = len(df) - len(sub)
            if len(sub) >= max(10, len(predictors) + 3):
                model_df = sub[["region", "year", outcome]].copy()
                for i, p in enumerate(predictors, start=1):
                    model_df[f"x{i}"] = pd.to_numeric(sub[p], errors="coerce")
                model_df = model_df.dropna()
                has_region = model_df["region"].nunique() >= 2
                has_year = model_df["year"].nunique() >= 2
                base_rhs = [f"x{i}" for i in range(1, len(predictors) + 1)]
                rhs = list(base_rhs)
                if has_region:
                    rhs.append("C(region)")
                if has_year:
                    rhs.append("C(year)")
                formula = f"{outcome} ~ " + " + ".join(rhs)
                try:
                    import patsy
                    import statsmodels.formula.api as smf

                    def _rank_deficient(fml):
                        _, X = patsy.dmatrices(fml, model_df, return_type="dataframe")
                        return np.linalg.matrix_rank(X.values) < X.shape[1]

                    if _rank_deficient(formula) and (has_region or has_year):
                        warnings.append("外部变量与固定效应或彼此完全共线，回归改为不含固定效应的探索设定")
                        has_region = False
                        has_year = False
                        formula = f"{outcome} ~ " + " + ".join(base_rhs)
                    if _rank_deficient(formula):
                        warnings.append("所选外部变量之间存在完全共线，未估计回归，仅输出相关表")
                        fit = None
                    else:
                        if has_region and len(model_df) > model_df["region"].nunique():
                            fit = smf.ols(formula, data=model_df).fit(
                                cov_type="cluster", cov_kwds={"groups": model_df["region"]})
                            se_type = "按地区聚类稳健标准误"
                        else:
                            fit = smf.ols(formula, data=model_df).fit()
                            se_type = "普通 OLS 标准误"
                    if fit is not None:
                        ci = fit.conf_int()
                        rows = []
                        for idx, term in enumerate(fit.params.index):
                            disp = term
                            m = re.fullmatch(r"x(\d+)", str(term))
                            if m:
                                disp = predictors[int(m.group(1)) - 1]
                            rows.append({
                                "term": disp, "coef": round(float(fit.params.iloc[idx]), 6),
                                "std_err": round(float(fit.bse.iloc[idx]), 6),
                                "ci_lower": round(float(ci.iloc[idx, 0]), 6),
                                "ci_upper": round(float(ci.iloc[idx, 1]), 6),
                                "p_value": round(float(fit.pvalues.iloc[idx]), 6),
                            })
                        model_table = pd.DataFrame(rows)
                        _write_csv(model_table, model_path)
                        fit_summary = {"n": int(fit.nobs), "regions": int(model_df["region"].nunique()),
                                       "years": int(model_df["year"].nunique()), "dropped": int(dropped),
                                       "r2": float(fit.rsquared), "adj_r2": float(fit.rsquared_adj),
                                       "se_type": se_type, "formula": formula,
                                       "fixed_effects": [x for x, ok in [("region", has_region), ("year", has_year)] if ok]}
                except Exception as e:
                    warnings.append(f"回归估计失败：{type(e).__name__}: {e}")
            else:
                warnings.append("有效样本不足，未估计回归，仅输出相关表")
        else:
            warnings.append("缺少必要列，未估计回归，仅输出相关表")

    fit_path = outputs_dir / "association_fit.json"
    fit_written = False
    if fit_summary:
        fit_path.write_text(json.dumps(fit_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        fit_written = True

    lines = [
        "# 关联因素分析（解释性线索，不代表因果）", "",
        f"- 协议版本：{protocol.get('protocol_version', '')}",
        f"- 议题：{protocol.get('topic', {}).get('name', '')}",
        f"- 因变量：`{outcome}`（每万字主题词密度）",
        f"- 分析变量：{('、'.join(predictors) if predictors else '无')}",
        "- 解释边界：以下为探索性统计关联，不是因果效应；未使用伪造数据，未插值、未填 0。", "",
        "## 分年度相关（每年单独计算，不跨年合并）", "",
        "| 变量 | 年份数 | 中位 r | 最小 r | 最大 r | 最新年份 | 最新年份 r | 最新 p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in corr_df.iterrows():
        lines.append(f"| {r['variable']} | {int(r['n_years']) if pd.notna(r['n_years']) else 0} | {r['median_r']} | {r['min_r']} | "
                     f"{r['max_r']} | {r['latest_year'] if pd.notna(r['latest_year']) else ''} | {r['latest_r']} | {r['latest_p']} |")
    lines.append("")
    if len(model_table):
        fe = "、".join(fit_summary["fixed_effects"]) if fit_summary["fixed_effects"] else "无"
        lines += [
            "## 面板/多元回归结果", "",
            f"- 公式：`{fit_summary['formula']}`（x1…xk 依次对应：{'、'.join(predictors)}）",
            f"- 固定效应：{fe}；标准误：{fit_summary['se_type']}",
            f"- 样本量：{fit_summary['n']}；地区数：{fit_summary['regions']}；年份数：{fit_summary['years']}；因缺失剔除：{fit_summary['dropped']} 行",
            f"- R²：{fit_summary['r2']:.4f}；Adj. R²：{fit_summary['adj_r2']:.4f}", "",
            "| 变量 | 系数 | 标准误 | 95%CI下限 | 95%CI上限 | p值 |",
            "|---|---|---|---|---|---|",
        ]
        for _, r in model_table.iterrows():
            if str(r["term"]).startswith("C("):
                continue
            lines.append(f"| {r['term']} | {r['coef']:.4f} | {r['std_err']:.4f} | {r['ci_lower']:.4f} | "
                         f"{r['ci_upper']:.4f} | {r['p_value']:.4f} |")
        lines += ["", "> 固定效应项（C(region)、C(year)）已估计但未逐项列出；完整结果见 `association_model.csv`。", ""]
    else:
        lines += ["## 回归结果", "", "未估计回归（详见下方警告或缺少年份/地区标签）。", ""]
    lines += [
        "## 如何解读", "",
        "- 相关分析按年份分别计算（每一年只看省内地区之间的横向关系，不把不同年份合并）；回归在数据允许时同时控制地区固定效应和年份固定效应，以区分地区固有差异、年份共同变化和变量关联。",
        "- p 值较大（如 > 0.05）表示在当前样本与设定下证据不足，不能解读为“有显著影响”；也不能解读为“证明没有关系”。",
        "- 多个变量同时检验时未做多重比较校正，个别 p<0.05 需谨慎解读；应结合系数大小与 95% 置信区间整体判断。",
        "- 相关/回归只说明变量之间的统计关联，可能受到遗漏变量、反向因果、测量误差影响，不能写成“导致”“驱动”。",
        "- 若需要更严格的因果分析，请另行设计准自然实验（如 DID）或工具变量等，并明确假设。",
    ]
    if warnings:
        lines += ["", "## 警告", ""] + [f"- {w}" for w in warnings]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "status": "ok" if not warnings else "warning",
        "inputs": [str(ready_path)],
        "outputs": ([str(report_path), str(corr_path)]
                    + ([str(model_path)] if len(model_table) else [])
                    + ([str(fit_path)] if fit_written else [])),
        "warnings": warnings, "errors": [], "can_continue": True,
        "counts": {"correlations": len(corr_df), "predictors": len(predictors),
                   "models_run": 1 if len(model_table) else 0},
    }
