# -*- coding: utf-8 -*-
"""报告数据准备：区域板块、年度/省份/两省对比所需的数据处理。"""
from pathlib import Path

import numpy as np
import pandas as pd

from workflows import state as run_state

REGION_BLOCK_MAP = {
    "北京市": "东部", "天津市": "东部", "河北省": "东部", "上海市": "东部", "江苏省": "东部",
    "浙江省": "东部", "福建省": "东部", "山东省": "东部", "广东省": "东部", "海南省": "东部",
    "山西省": "中部", "安徽省": "中部", "江西省": "中部", "河南省": "中部", "湖北省": "中部", "湖南省": "中部",
    "内蒙古自治区": "西部", "广西壮族自治区": "西部", "重庆市": "西部", "四川省": "西部", "贵州省": "西部",
    "云南省": "西部", "西藏自治区": "西部", "陕西省": "西部", "甘肃省": "西部", "青海省": "西部",
    "宁夏回族自治区": "西部", "新疆维吾尔自治区": "西部",
    "辽宁省": "东北", "吉林省": "东北", "黑龙江省": "东北",
}
BLOCK_ORDER = ["东部", "中部", "西部", "东北", "其他"]

VAR_LABELS = {
    "gdp_per_capita": "人均GDP（万元/人）",
    "rd_intensity": "研发投入强度（%）",
    "fiscal_per_capita": "人均财政收入（万元/人）",
    "gdp_per_capita_yuan": "人均GDP（元/人）",
    "population_10k": "年末常住人口（万人）",
    "general_public_budget_revenue_100m": "地方一般公共预算收入（亿元）",
    "rd_expenditure_100m": "研发经费（亿元）",
}

METRIC_COLS = {
    "region", "province", "year", "n_docs", "keyword_hits", "effective_char_count", "topic_per_10k",
    "mentioned", "sentence_count", "topic_sentence_count", "topic_sentence_share", "protocol_version",
    "sample_group", "doc_id", "doc_sha256", "区域板块",
}


def region_block(name):
    return REGION_BLOCK_MAP.get(str(name or "").strip(), "其他")


def _read_csv(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def prepare_report_data(protocol, project_root):
    root = Path(project_root).resolve()
    processed = root / protocol["outputs"]["processed_dir"]
    doc = _read_csv(processed / "doc_metrics.csv")
    ry = _read_csv(processed / "region_year_metrics.csv")
    ready = _read_csv(processed / "analysis_ready_panel.csv")
    step_states = run_state.step_states(protocol, root)
    merge_fresh = bool(step_states.get("merge_external_panel", {}).get("fresh"))
    stale_note = ""
    if ready is not None and len(ready) and not merge_fresh:
        # 融合结果不是基于当前协议/当前测量数据算出的，不能优先展示
        stale_note = "外部数据融合结果已过期（关键词、语料或上游测量已变化），当前展示改用最新的地区—年份测量数据；请重新运行“外部数据融合”。"
        base = ry
    else:
        base = ready if ready is not None and len(ready) else ry
    if base is None or not len(base):
        return {"ready": False, "panel": None, "doc": doc, "ry": ry, "ext_vars": [],
                "year_stats": pd.DataFrame(), "province_summary": pd.DataFrame(),
                "block_stats": pd.DataFrame(), "latest_year": None, "first_year": None,
                "latest_rank": pd.DataFrame(), "step_states": step_states, "stale_note": stale_note}

    panel = base.copy()
    if "region" not in panel.columns and "province" in panel.columns:
        panel = panel.rename(columns={"province": "region"})
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce")
    panel = panel.dropna(subset=["year"]).copy()
    panel["year"] = panel["year"].astype(int)
    panel["topic_per_10k"] = pd.to_numeric(panel["topic_per_10k"], errors="coerce")
    panel["region"] = panel["region"].fillna("").astype(str).str.strip()
    panel = panel[panel["region"] != ""].copy()
    panel["区域板块"] = panel["region"].map(region_block)
    if "keyword_hits" not in panel.columns:
        panel["keyword_hits"] = np.nan

    ext_vars = []
    for c in panel.columns:
        if c in METRIC_COLS or str(c).endswith("_dup"):
            continue
        if pd.api.types.is_numeric_dtype(panel[c]) and panel[c].notna().sum() >= 3 and panel[c].nunique(dropna=True) >= 2:
            ext_vars.append(c)
    preferred = ["gdp_per_capita", "rd_intensity", "fiscal_per_capita"]
    ext_vars = [v for v in preferred if v in ext_vars] + [v for v in ext_vars if v not in preferred]

    # 年度统计（每一年内单独统计，不跨年合并）
    year_stats = panel.groupby("year").agg(
        n_regions=("region", "count"), mean=("topic_per_10k", "mean"),
        median=("topic_per_10k", "median"), q25=("topic_per_10k", lambda s: s.quantile(0.25)),
        q75=("topic_per_10k", lambda s: s.quantile(0.75)),
        min=("topic_per_10k", "min"), max=("topic_per_10k", "max"),
    ).reset_index()
    zeros = panel.assign(_zero=(pd.to_numeric(panel["keyword_hits"], errors="coerce") == 0)).groupby("year")["_zero"].sum().reset_index(name="zero_count")
    year_stats = year_stats.merge(zeros, on="year", how="left")
    for c in ["mean", "median", "q25", "q75", "min", "max"]:
        year_stats[c] = year_stats[c].astype(float).round(4)

    # 分省汇总
    prov_rows = []
    for reg, g in panel.groupby("region"):
        g = g.sort_values("year")
        first, last = g.iloc[0], g.iloc[-1]
        hit_years = g[g["topic_per_10k"] > 0]
        top = g.loc[g["topic_per_10k"].idxmax()]
        prov_rows.append({
            "地区": reg, "区域板块": region_block(reg),
            "起始年份": int(first["year"]), "起始密度": round(float(first["topic_per_10k"]), 4),
            "最新年份": int(last["year"]), "最新密度": round(float(last["topic_per_10k"]), 4),
            "变化量": round(float(last["topic_per_10k"]) - float(first["topic_per_10k"]), 4),
            "均值": round(float(g["topic_per_10k"].mean()), 4),
            "最高年份": int(top["year"]), "最高密度": round(float(top["topic_per_10k"]), 4),
            "首次提及年份": int(hit_years.iloc[0]["year"]) if len(hit_years) else None,
        })
    province_summary = pd.DataFrame(prov_rows)

    block_stats = panel.groupby(["区域板块", "year"], as_index=False).agg(
        mean=("topic_per_10k", "mean"), median=("topic_per_10k", "median"), n_regions=("region", "count"))
    for c in ["mean", "median"]:
        block_stats[c] = block_stats[c].astype(float).round(4)

    latest_year = int(panel["year"].max())
    first_year = int(panel["year"].min())
    latest_rank = panel[panel["year"] == latest_year].sort_values("topic_per_10k", ascending=False).reset_index(drop=True)
    return {
        "ready": True, "panel": panel, "doc": doc, "ry": ry, "ext_vars": ext_vars,
        "year_stats": year_stats, "province_summary": province_summary, "block_stats": block_stats,
        "latest_year": latest_year, "first_year": first_year, "latest_rank": latest_rank,
        "step_states": step_states, "stale_note": stale_note,
    }


def pair_summary(data, province_a, province_b, factor=None):
    panel = data.get("panel")
    latest = data.get("latest_year")
    out = {"province_a": province_a, "province_b": province_b, "latest_year": latest}
    if panel is None or not len(panel):
        return out
    for tag, prov in [("a", province_a), ("b", province_b)]:
        g = panel[panel["region"] == prov].sort_values("year")
        if not len(g):
            out[tag] = None
            continue
        first, last = g.iloc[0], g.iloc[-1]
        hits = g[g["topic_per_10k"] > 0]
        top = g.loc[g["topic_per_10k"].idxmax()]
        out[tag] = {
            "latest": float(last["topic_per_10k"]), "latest_year": int(last["year"]),
            "first_year": int(first["year"]), "first_value": float(first["topic_per_10k"]),
            "mean": round(float(g["topic_per_10k"].mean()), 4),
            "peak_year": int(top["year"]), "peak_value": round(float(top["topic_per_10k"]), 4),
            "first_mention": int(hits.iloc[0]["year"]) if len(hits) else None,
            "block": region_block(prov),
        }
    if out.get("a") and out.get("b"):
        va, vb = out["a"]["latest"], out["b"]["latest"]
        out["gap"] = round(abs(va - vb), 4)
        hi, lo = max(va, vb), min(va, vb)
        out["ratio"] = round(hi / lo, 1) if lo > 0 else None
        out["higher"] = province_a if va > vb else (province_b if vb > va else "持平")
    if factor and factor in panel.columns:
        out["factor"] = factor
        latest_rows = panel[panel["year"] == latest]
        vals = {}
        for prov in [province_a, province_b]:
            row = latest_rows[latest_rows["region"] == prov]
            vals[prov] = float(pd.to_numeric(row.iloc[0][factor], errors="coerce")) if len(row) else None
        out["factor_values"] = vals
        out["factor_mean"] = float(pd.to_numeric(latest_rows[factor], errors="coerce").mean())
    return out
