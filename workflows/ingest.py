# -*- coding: utf-8 -*-
"""语料接入与质量检查：扫描、解析、标准化、去重、缺年检查、清单与质量报告。"""
import os, re, csv, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd

from workflows.cleaning import clean_text, effective_char_count

CENTRAL = "国务院"
PROVINCES = [
    "北京市", "天津市", "河北省", "山西省", "内蒙古自治区", "辽宁省", "吉林省", "黑龙江省",
    "上海市", "江苏省", "浙江省", "安徽省", "福建省", "江西省", "山东省", "河南省", "湖北省",
    "湖南省", "广东省", "广西壮族自治区", "海南省", "重庆市", "四川省", "贵州省", "云南省",
    "西藏自治区", "陕西省", "甘肃省", "青海省", "宁夏回族自治区", "新疆维吾尔自治区",
]

_ALIASES = {}
for _p in PROVINCES:
    _ALIASES[_p] = _p
    short = _p
    for suffix in ["壮族自治区", "回族自治区", "维吾尔自治区", "自治区", "省", "市"]:
        if short.endswith(suffix):
            short = short[:-len(suffix)]
            break
    _ALIASES[short] = _p
_ALIASES.update({
    "内蒙古": "内蒙古自治区", "广西": "广西壮族自治区", "广西壮族": "广西壮族自治区",
    "宁夏": "宁夏回族自治区", "宁夏回族": "宁夏回族自治区",
    "新疆": "新疆维吾尔自治区", "新疆维吾尔": "新疆维吾尔自治区",
    "西藏": "西藏自治区", "国务院": CENTRAL,
})

MANIFEST_COLS = ["doc_id", "region", "year", "file_name", "relative_path", "file_sha256",
                 "parser", "raw_char_count", "effective_char_count", "parse_status",
                 "include_status", "issue_type", "issue_message"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_region(name: str):
    if not name:
        return None
    s = str(name).strip().replace(" ", "").replace("\u3000", "")
    return _ALIASES.get(s)


def parse_metadata(path: Path):
    stem = path.stem
    m = re.match(r"^(\d{4})[_-](.+)$", stem)
    if not m:
        return None, None, stem
    try:
        year = int(m.group(1))
    except ValueError:
        return None, None, stem
    raw_region = m.group(2).strip()
    return year, normalize_region(raw_region), raw_region


def read_document(path: Path):
    suffix = path.suffix.lower()
    try:
        if suffix in (".md", ".txt"):
            raw = path.read_bytes()
            for enc in ("utf-8-sig", "utf-8", "gb18030"):
                try:
                    return raw.decode(enc), ("markdown_text" if suffix == ".md" else "txt_text"), None
                except UnicodeDecodeError:
                    continue
            return raw.decode("utf-8", errors="replace"), ("markdown_text" if suffix == ".md" else "txt_text"), None
        if suffix == ".docx":
            from docx import Document
            doc = Document(str(path))
            text = "\n".join(p.text for p in doc.paragraphs)
            return text, "python_docx", None
    except Exception as e:
        return "", "unsupported", f"{type(e).__name__}: {e}"
    return "", "unsupported", f"unsupported suffix: {suffix}"


def _write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def run_ingest(protocol, project_root):
    root = Path(project_root).resolve()
    ingest_cfg = protocol["ingest"]
    corpus_dir = (root / ingest_cfg["corpus_dir"]).resolve()
    processed_dir = (root / protocol["outputs"]["processed_dir"])
    outputs_dir = (root / protocol["outputs"]["outputs_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    provinces = list(protocol.get("research_scope", {}).get("provinces") or PROVINCES)
    central_region = protocol.get("research_scope", {}).get("central_region", CENTRAL)
    year_start = int(protocol["research_scope"]["year_start"])
    year_end = int(protocol["research_scope"]["year_end"])
    min_chars = int(ingest_cfg.get("min_effective_chars", 100))
    patterns = ingest_cfg.get("file_patterns", ["*.md", "*.txt", "*.docx"])

    warnings, errors = [], []
    if not corpus_dir.is_dir():
        return {"status": "error", "inputs": [str(corpus_dir)], "outputs": [],
                "warnings": [], "errors": [f"语料目录不存在：{corpus_dir}"], "can_continue": False}

    files = []
    for pat in patterns:
        files.extend(corpus_dir.rglob(pat))
    files = sorted(set(str(p) for p in files if p.is_file()))

    rows = []
    file_counter = Counter()
    valid_rows = []
    for fp in files:
        path = Path(fp)
        year, region, raw_region = parse_metadata(path)
        raw_text, parser, parse_err = read_document(path)
        cleaned = clean_text(raw_text) if raw_text else ""
        eff = effective_char_count(cleaned)
        raw_len = len(raw_text or "")
        file_hash = sha256_file(path)
        rel = os.path.relpath(path, root).replace("\\", "/")
        base_id = f"{year}_{region}" if (year is not None and region) else path.stem
        file_counter[base_id] += 1
        doc_id = base_id if file_counter[base_id] == 1 else f"{base_id}_dup{file_counter[base_id]}"

        parse_status = "ok"
        include_status = "included"
        issue_type = ""
        issue_message = ""

        if parse_err:
            parse_status, include_status = "parse_error", "excluded_invalid"
            issue_type, issue_message = "parse_error", parse_err
        elif raw_len == 0 or eff == 0:
            parse_status, include_status = "empty", "excluded_invalid"
            issue_type, issue_message = "empty_text", "文件为空或无可计数字符"
        elif eff < min_chars:
            parse_status, include_status = "too_short", "excluded_invalid"
            issue_type, issue_message = "too_short", f"有效字数 {eff} < {min_chars}"
        elif year is None:
            parse_status, include_status = "ok", "excluded_manual_review"
            issue_type, issue_message = "year_unknown", "无法从文件名识别年份"
        elif year < year_start or year > year_end:
            parse_status, include_status = "ok", "excluded_out_of_scope"
            issue_type, issue_message = "year_out_of_scope", f"年份 {year} 超出 {year_start}-{year_end}"
        elif region is None:
            parse_status, include_status = "ok", "excluded_manual_review"
            issue_type, issue_message = "region_unknown", f"无法识别地区：{raw_region}"
        elif region != central_region and region not in provinces:
            parse_status, include_status = "ok", "excluded_manual_review"
            issue_type, issue_message = "region_out_of_scope", f"地区不在本研究范围：{region}"
        elif region == central_region:
            include_status = "excluded_central"
            issue_type, issue_message = "", "国务院文本单独保存，不纳入省级面板"
        else:
            include_status = "included"

        row = {
            "doc_id": doc_id, "region": region or "", "year": year if year is not None else "",
            "file_name": path.name, "relative_path": rel, "file_sha256": file_hash,
            "parser": parser, "raw_char_count": raw_len, "effective_char_count": eff,
            "parse_status": parse_status, "include_status": include_status,
            "issue_type": issue_type, "issue_message": issue_message,
        }
        rows.append(row)
        if parse_status == "ok" and include_status in ("included", "excluded_central"):
            valid_rows.append(row)

    # 重复检查（地区-年份、内容哈希）
    valid_rows.sort(key=lambda r: (r["year"], r["region"], r["file_name"]))
    seen_key, seen_hash, seen_names = {}, {}, {}
    for r in valid_rows:
        key = (r["year"], r["region"])
        if key in seen_names:
            r["include_status"] = "excluded_duplicate"
            r["issue_type"] = "duplicate_region_year"
            r["issue_message"] = f"与 {seen_names[key]} 重复（{r['year']} {r['region']}）"
        else:
            seen_names[key] = r["file_name"]
        h = r["file_sha256"]
        if r["include_status"] != "excluded_duplicate":
            if h in seen_hash:
                r["include_status"] = "excluded_duplicate"
                r["issue_type"] = "duplicate_content"
                r["issue_message"] = f"内容哈希与 {seen_hash[h]} 相同"
            else:
                seen_hash[h] = r["file_name"]

    # 缺年检查：31 省 + 国务院
    existing = {(r["year"], r["region"]): r["include_status"] for r in valid_rows
                if r["include_status"] in ("included", "excluded_central")}
    expected_units = list(provinces) + [central_region]
    missing = []
    for unit in expected_units:
        for y in range(year_start, year_end + 1):
            if (y, unit) not in existing:
                missing.append((y, unit))
                rows.append({
                    "doc_id": f"{y}_{unit}_missing", "region": unit, "year": y,
                    "file_name": "", "relative_path": "", "file_sha256": "", "parser": "none",
                    "raw_char_count": 0, "effective_char_count": 0, "parse_status": "missing",
                    "include_status": "missing", "issue_type": "missing_year",
                    "issue_message": f"缺少 {y} 年 {unit} 报告",
                })

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLS)
    manifest["year"] = manifest["year"].astype(str)
    manifest = manifest.sort_values(["year", "region", "file_name"], kind="mergesort").reset_index(drop=True)
    manifest_path = processed_dir / "corpus_manifest.csv"
    _write_csv(manifest, manifest_path)

    # 人工处理清单
    review_mask = manifest["include_status"].isin(
        ["excluded_manual_review", "excluded_duplicate", "excluded_invalid", "excluded_out_of_scope", "missing"])
    manual = manifest[review_mask].copy()
    manual_path = outputs_dir / "manual_review.csv"
    _write_csv(manual, manual_path)

    # 覆盖矩阵
    cov_rows = []
    status_map = defaultdict(set)
    for r in rows:
        if r["include_status"] == "included":
            status_map[(r["region"], int(r["year"]))].add("included")
        elif r["include_status"] == "excluded_central":
            status_map[(r["region"], int(r["year"]))].add("central")
        elif r["include_status"] == "missing":
            status_map[(r["region"], int(r["year"]))].add("missing")
        elif r["include_status"] in ("excluded_invalid", "excluded_duplicate", "excluded_out_of_scope", "excluded_manual_review"):
            status_map[(r["region"], int(r["year"]))].add(r["include_status"])
    years = list(range(year_start, year_end + 1))
    for unit in expected_units:
        row = {"region": unit}
        for y in years:
            s = status_map.get((unit, y), set())
            if "included" in s:
                row[str(y)] = "included"
            elif "central" in s:
                row[str(y)] = "central"
            elif "missing" in s or not s:
                row[str(y)] = "missing"
            else:
                row[str(y)] = sorted(s)[0].replace("excluded_", "")
        cov_rows.append(row)
    cov = pd.DataFrame(cov_rows)
    cov_path = outputs_dir / "coverage_matrix.csv"
    _write_csv(cov, cov_path)

    # 质量报告
    included = manifest[manifest["include_status"] == "included"]
    central = manifest[manifest["include_status"] == "excluded_central"]
    issue_counts = manifest[manifest["issue_type"] != ""]["issue_type"].value_counts().to_dict()
    total_files = len(files)
    missing_prov = len(missing)
    expected_prov_years = len(provinces) * len(years)
    try:
        corpus_display = corpus_dir.resolve().relative_to(root).as_posix()
    except ValueError:
        corpus_display = corpus_dir.name
    lines = [
        "# 数据质量报告", "",
        f"- 协议版本：{protocol['protocol_version']}",
        f"- 语料目录：`{corpus_display}`",
        f"- 扫描文件数：{total_files}（清单行数：{len(manifest)}，含缺年登记 {len(missing)} 行）",
        f"- 纳入省级面板：{len(included)} / {expected_prov_years} 个省份-年份（{len(provinces)} 个省级单位 × {len(years)} 年）",
        f"- 国务院文本：{len(central)} 份（单独保存，不进入省级面板）",
        f"- 缺年登记：{missing_prov}（省级 {sum(1 for y,u in missing if u != central_region)}，国务院 {sum(1 for y,u in missing if u == central_region)}）",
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
        "", "## 覆盖说明", "",
        f"- {len(provinces)} 个省级单位应覆盖 {expected_prov_years} 个省份-年份；实际纳入 {len(included)} 个。",
        "- 缺失语料不会填 0；缺失会登记为 `missing`，并在 `coverage_matrix.csv` 中显示。",
        "- 国务院文本单独保存在 `central_attention.csv`，不进入省级面板排名与回归。",
        "- 详细覆盖矩阵见 `outputs/coverage_matrix.csv`。",
    ]
    report_path = outputs_dir / "data_quality_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    status = "ok"
    if missing or len(manual) or errors:
        status = "warning" if not errors else "error"
    if len(included) == 0:
        status = "error"
        errors.append("没有可纳入省级面板的有效报告")
    return {
        "status": status,
        "inputs": [str(corpus_dir)],
        "outputs": [str(manifest_path), str(manual_path), str(cov_path), str(report_path)],
        "warnings": warnings + ([f"存在 {len(manual)} 条异常/人工处理记录"] if len(manual) else [])
                    + ([f"存在 {len(missing)} 个缺年"] if missing else []),
        "errors": errors,
        "can_continue": len(included) > 0,
        "counts": {"files": total_files, "included_province_rows": len(included),
                   "central_rows": len(central), "missing": len(missing),
                   "manual_rows": len(manual)},
    }
