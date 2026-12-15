# -*- coding: utf-8 -*-
"""内置常用资料库：政府工作报告语料、省域宏观统计、参考词表。"""
import shutil
from pathlib import Path

import pandas as pd

REPORTS_REL = "resources/政府工作报告"
STATS_REL = "resources/省域宏观统计/provincial_stats_2015_2025.csv"
STATS_DOC_REL = "resources/省域宏观统计/数据来源与口径说明.md"
DICTS_REL = "resources/参考词表"


def builtin_reports_dir(root):
    return Path(root).resolve() / REPORTS_REL


def builtin_stats_file(root):
    return Path(root).resolve() / STATS_REL


def builtin_stats_doc(root):
    return Path(root).resolve() / STATS_DOC_REL


def list_dictionaries(root):
    d = Path(root).resolve() / DICTS_REL
    out = []
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.txt")):
        words = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        out.append({"label": p.stem, "path": p, "keywords": words, "keywords_text": "、".join(words)})
    return out


def corpus_overview(root):
    rdir = builtin_reports_dir(root)
    files = sorted(rdir.glob("*.md")) if rdir.is_dir() else []
    years, regions = set(), set()
    for p in files:
        stem = p.stem
        if "_" in stem:
            y, r = stem.split("_", 1)
            if y.isdigit():
                years.add(int(y))
            regions.add(r)
    return {"exists": rdir.is_dir(), "path": rdir, "files": len(files),
            "years": (min(years), max(years)) if years else (None, None),
            "regions": len(regions)}


def stats_overview(root):
    p = builtin_stats_file(root)
    if not p.exists():
        return {"exists": False, "path": p, "rows": 0, "columns": [], "year_min": None, "year_max": None, "provinces": 0}
    df = pd.read_csv(p)
    year_col = "year" if "year" in df.columns else None
    prov_col = "province" if "province" in df.columns else None
    return {
        "exists": True, "path": p, "rows": len(df), "columns": list(df.columns),
        "year_min": int(df[year_col].min()) if year_col else None,
        "year_max": int(df[year_col].max()) if year_col else None,
        "provinces": int(df[prov_col].nunique()) if prov_col else 0,
    }


def copy_stats_to_project(root, protocol, dest_root=None):
    """把内置省域统计复制到当前项目外部数据目录；dest_root 用于云端会话工作区。"""
    src = builtin_stats_file(root)
    if not src.exists():
        raise FileNotFoundError(f"内置统计文件不存在：{src}")
    target_root = Path(dest_root if dest_root is not None else root).resolve()
    dest_dir = target_root / protocol["external_data"]["dir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    doc_src = builtin_stats_doc(root)
    if doc_src.exists():
        shutil.copy2(doc_src, dest_dir / doc_src.name)
    return dest
