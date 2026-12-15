# -*- coding: utf-8 -*-
"""稳健性检查：替代指标口径、留一关键词敏感性、替代词典敏感性与报告长度诊断（确定性计算）。

思路：不改变主指标，只回答"换一种合理口径/去掉一个词/换一套相近词表后，地区—年份的
相对排序是否稳定"。输出以 Spearman 排名相关为主，并给出可写入方法附录的诊断表。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from workflows import resources
from workflows.cleaning import compute_metrics
from workflows.ingest import read_document


def _spearman(x, y):
    s = pd.DataFrame({"x": pd.to_numeric(pd.Series(x), errors="coerce"),
                      "y": pd.to_numeric(pd.Series(y), errors="coerce")}).dropna()
    if len(s) < 3:
        return None
    rx, ry = s["x"].rank(), s["y"].rank()
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _compare_measures(df, main_col, alt_col):
    """返回 (整体 Spearman, 分年 Spearman 中位数, 可比年份数)。"""
    overall = _spearman(df[main_col], df[alt_col])
    per_year = []
    for _, g in df.groupby("year"):
        v = _spearman(g[main_col], g[alt_col])
        if v is not None:
            per_year.append(v)
    med = float(np.median(per_year)) if per_year else None
    return overall, med, len(per_year)


def _fmt(v, nd=3):
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except Exception:
        pass
    return f"{float(v):.{nd}f}"


def run_robustness(protocol, project_root):
    root = Path(project_root).resolve()
    proc = root / protocol["outputs"]["processed_dir"]
    outd = root / protocol["outputs"]["outputs_dir"]
    outd.mkdir(parents=True, exist_ok=True)
    doc_path = proc / "doc_metrics.csv"
    ry_path = proc / "region_year_metrics.csv"
    ev_path = proc / "topic_evidence.csv"
    warnings, errors = [], []
    if not (doc_path.exists() and ry_path.exists()):
        return {"status": "error", "inputs": [str(doc_path), str(ry_path)], "outputs": [],
                "warnings": [], "errors": ["未找到测量结果（doc_metrics.csv / region_year_metrics.csv），请先完成文本测量"],
                "can_continue": False}

    ry = pd.read_csv(ry_path)
    if not len(ry):
        report = outd / "robustness_report.md"
        report.write_text("# 稳健性检查报告\n\n- 状态：没有地区—年份观测（文档缺少年份或地区标签），未执行稳健性检查。\n",
                          encoding="utf-8")
        return {"status": "warning", "inputs": [str(ry_path)], "outputs": [str(report)],
                "warnings": ["没有地区—年份观测，跳过稳健性检查"], "errors": [], "can_continue": True,
                "counts": {"observations": 0, "keywords": len(protocol.get("keywords") or [])}}

    ry["year"] = pd.to_numeric(ry["year"], errors="coerce")
    ry = ry.dropna(subset=["year"]).copy()
    ry["year"] = ry["year"].astype(int)
    ry["topic_per_10k"] = pd.to_numeric(ry["topic_per_10k"], errors="coerce")
    ry["effective_char_count"] = pd.to_numeric(ry.get("effective_char_count"), errors="coerce")
    ry["keyword_hits"] = pd.to_numeric(ry.get("keyword_hits"), errors="coerce")
    n_obs = len(ry)
    keywords = [str(k) for k in (protocol.get("keywords") or [])]
    results_rows = []

    # ---------- 1. 替代指标（由 doc_metrics 聚合） ----------
    doc = pd.read_csv(doc_path)
    manifest_path = proc / "corpus_manifest.csv"
    if manifest_path.exists():
        man = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        for col in ("doc_id", "relative_path", "raw_char_count"):
            if col not in man.columns:
                man[col] = ""
        doc = doc.merge(man[["doc_id", "relative_path", "raw_char_count"]].drop_duplicates("doc_id"),
                        on="doc_id", how="left")
    if "sample_group" in doc.columns:
        doc_r = doc[doc["sample_group"] != "central"].copy()
    else:
        doc_r = doc.copy()
    doc_r["year"] = pd.to_numeric(doc_r.get("year"), errors="coerce")
    doc_r = doc_r.dropna(subset=["year"]).copy()
    doc_r["year"] = doc_r["year"].astype(int)
    doc_r["region"] = doc_r.get("region", "").fillna("").astype(str).str.strip()
    for c in ("keyword_hits", "effective_char_count", "raw_char_count", "mentioned", "topic_sentence_share"):
        if c in doc_r.columns:
            doc_r[c] = pd.to_numeric(doc_r[c], errors="coerce")

    alt_frame = ry[["region", "year", "topic_per_10k", "topic_sentence_share" if "topic_sentence_share" in ry.columns else "topic_per_10k"]].copy()
    if "raw_char_count" in doc_r.columns:
        d2 = doc_r[doc_r["raw_char_count"].fillna(0) > 0]
        raw_agg = d2.groupby(["region", "year"], as_index=False).agg(
            hits=("keyword_hits", "sum"), raw_chars=("raw_char_count", "sum"))
        raw_agg["raw_denominator_per_10k"] = raw_agg["hits"] / raw_agg["raw_chars"] * 10000
        alt_frame = alt_frame.merge(raw_agg[["region", "year", "raw_denominator_per_10k"]],
                                    on=["region", "year"], how="left")
    if "mentioned" in doc_r.columns:
        m_agg = doc_r.groupby(["region", "year"], as_index=False).agg(mentioned_doc_share=("mentioned", "mean"))
        alt_frame = alt_frame.merge(m_agg, on=["region", "year"], how="left")

    alt_defs = []
    if "topic_sentence_share" in alt_frame.columns:
        alt_defs.append(("topic_sentence_share", "议题句占比（命中句子数 / 总句数）"))
    if "raw_denominator_per_10k" in alt_frame.columns:
        alt_defs.append(("raw_denominator_per_10k", "原始字符数作分母（命中 / 原始字符 × 10000）"))
    if "mentioned_doc_share" in alt_frame.columns:
        alt_defs.append(("mentioned_doc_share", "提及文档占比（该地区—年份内命中文档比例）"))
    for col, label in alt_defs:
        overall, med, ny = _compare_measures(alt_frame, "topic_per_10k", col)
        results_rows.append({"类型": "替代指标", "名称": label, "整体Spearman": _fmt(overall),
                             "分年中位Spearman": _fmt(med), "可比年份数": ny, "说明": col})
        if overall is not None and overall < 0.6:
            warnings.append(f"替代口径「{label}」与主指标的排名一致性较低（Spearman={overall:.2f}）")

    # ---------- 2. 留一关键词敏感性 ----------
    loo_rows = []
    total_hits = float(ry["keyword_hits"].sum()) if "keyword_hits" in ry.columns else 0.0
    if ev_path.exists() and total_hits > 0:
        ev = pd.read_csv(ev_path)
        if len(ev):
            ev["year"] = pd.to_numeric(ev["year"], errors="coerce")
            ev = ev.dropna(subset=["year"]).copy()
            ev["year"] = ev["year"].astype(int)
            ev["region"] = ev.get("region", "").fillna("").astype(str).str.strip()
            ev["hit_count"] = pd.to_numeric(ev["hit_count"], errors="coerce").fillna(0)
            base = ry[["region", "year", "keyword_hits", "effective_char_count", "topic_per_10k"]].copy()
            for kw in keywords:
                kdf = ev[ev["keyword"].astype(str) == kw].groupby(["region", "year"], as_index=False)["hit_count"].sum()
                m = base.merge(kdf, on=["region", "year"], how="left")
                m["hit_count"] = m["hit_count"].fillna(0)
                m["density_minus"] = np.where(m["effective_char_count"] > 0,
                                              (m["keyword_hits"] - m["hit_count"]) / m["effective_char_count"] * 10000,
                                              np.nan)
                overall, med, ny = _compare_measures(m, "topic_per_10k", "density_minus")
                loo_rows.append({"关键词": kw, "命中占比": round(float(m["hit_count"].sum()) / total_hits, 4),
                                 "剔除后整体Spearman": overall, "剔除后分年中位Spearman": med,
                                 "可比年份数": ny})
        loo = pd.DataFrame(loo_rows)
        if len(loo):
            loo = loo.sort_values(["剔除后整体Spearman", "命中占比"], ascending=[True, False]).reset_index(drop=True)
            loo_out = outd / "robustness_leave_one_out.csv"
            loo.assign(**{"剔除后整体Spearman": pd.to_numeric(loo["剔除后整体Spearman"], errors="coerce").round(4),
                          "剔除后分年中位Spearman": pd.to_numeric(loo["剔除后分年中位Spearman"], errors="coerce").round(4)}).to_csv(
                loo_out, index=False, encoding="utf-8-sig")
            worst = loo.dropna(subset=["剔除后整体Spearman"]).head(1)
            if len(worst) and float(worst.iloc[0]["剔除后整体Spearman"]) < 0.8:
                warnings.append(f"剔除关键词「{worst.iloc[0]['关键词']}」后排名一致性降至 "
                                f"{float(worst.iloc[0]['剔除后整体Spearman']):.2f}")
    else:
        loo = pd.DataFrame()

    # ---------- 3. 替代词典敏感性 ----------
    dict_rows = []
    dicts = resources.list_dictionaries(root)
    kw_set = {k.strip().lower() for k in keywords if k.strip()}
    matched_dicts = []
    for d in dicts:
        dset = {str(k).strip().lower() for k in d["keywords"] if str(k).strip()}
        if not dset:
            continue
        inter, union = kw_set & dset, kw_set | dset
        jaccard = len(inter) / len(union) if union else 0.0
        if jaccard >= 0.15 and dset != kw_set:
            matched_dicts.append((d, jaccard, len(inter)))
    if matched_dicts and manifest_path.exists():
        man_map = {str(r["doc_id"]): r for _, r in man.iterrows()}
        doc_base = [r for _, r in doc.iterrows()]
        cached_raw = {}
        for d, jaccard, inter_n in matched_dicts:
            delimiters = "".join(protocol.get("sentences", {}).get("delimiters", ["。", "！", "？", "；", ";", "!", "?"]))
            doc_rows = []
            read_fail = 0
            for r in doc_base:
                doc_id = str(r.get("doc_id", ""))
                rel = man_map.get(doc_id, {}).get("relative_path", "") if doc_id in man_map else ""
                if not rel:
                    continue
                if rel not in cached_raw:
                    fp = Path(rel) if Path(rel).is_absolute() else root / rel
                    if not fp.exists():
                        cached_raw[rel] = None
                    else:
                        raw, _parser, err = read_document(fp)
                        cached_raw[rel] = None if err else raw
                raw = cached_raw[rel]
                if raw is None:
                    read_fail += 1
                    continue
                m = compute_metrics(raw, d["keywords"], protocol.get("protocol_version", ""), delimiters)
                yr = pd.to_numeric(pd.Series([r.get("year")]), errors="coerce").iloc[0]
                if pd.isna(yr):
                    continue
                doc_rows.append({
                    "region": str(r.get("region", "")).strip(),
                    "year": int(yr),
                    "sample_group": r.get("sample_group", "region"),
                    "keyword_hits": m["keyword_hits"],
                    "effective_char_count": m["effective_char_count"],
                })
            if read_fail:
                warnings.append(f"替代词典「{d['label']}」有 {read_fail} 篇文档无法重新读取，已跳过")
            if not doc_rows:
                continue
            dd = pd.DataFrame(doc_rows)
            dd = dd[(dd["sample_group"] != "central") & (dd["region"] != "")]
            agg = dd.groupby(["region", "year"], as_index=False).agg(hits=("keyword_hits", "sum"),
                                                                       eff=("effective_char_count", "sum"))
            agg["alt_density"] = np.where(agg["eff"] > 0, agg["hits"] / agg["eff"] * 10000, np.nan)
            mm = ry[["region", "year", "topic_per_10k"]].merge(agg[["region", "year", "alt_density"]],
                                                               on=["region", "year"], how="inner")
            overall, med, ny = _compare_measures(mm, "topic_per_10k", "alt_density")
            dict_rows.append({"替代词典": d["label"], "词数": len(d["keywords"]), "与主词典重叠词数": inter_n,
                              "Jaccard": round(jaccard, 3), "整体Spearman": overall,
                              "分年中位Spearman": med, "可比年份数": ny})
            if overall is not None and overall < 0.6:
                warnings.append(f"替代词典「{d['label']}」与主词典排名一致性较低（Spearman={overall:.2f}）")
    dict_df = pd.DataFrame(dict_rows)
    if len(dict_df):
        dd_out = outd / "robustness_dictionary_sensitivity.csv"
        dict_df.assign(**{"整体Spearman": pd.to_numeric(dict_df["整体Spearman"], errors="coerce").round(4),
                          "分年中位Spearman": pd.to_numeric(dict_df["分年中位Spearman"], errors="coerce").round(4)}).to_csv(
            dd_out, index=False, encoding="utf-8-sig")

    # ---------- 4. 指标诊断（零命中、分布、报告长度） ----------
    valid_density = ry["topic_per_10k"].dropna()
    zero_share = float((valid_density == 0).mean()) if len(valid_density) else None
    skew = float(valid_density.skew()) if len(valid_density) >= 3 else None
    len_corr = None
    len_corr_sp = None
    if "effective_char_count" in ry.columns and ry["effective_char_count"].notna().sum() >= 3:
        sub = ry[["effective_char_count", "topic_per_10k"]].dropna()
        if len(sub) >= 3 and sub["effective_char_count"].nunique() > 1 and sub["topic_per_10k"].nunique() > 1:
            len_corr = float(sub["effective_char_count"].corr(sub["topic_per_10k"]))
            len_corr_sp = _spearman(sub["effective_char_count"], sub["topic_per_10k"])
            if len_corr_sp is not None and abs(len_corr_sp) >= 0.5:
                warnings.append(f"报告长度与密度排名相关较强（Spearman={len_corr_sp:.2f}），需注意分母长度带来的口径影响")

    metrics_out = alt_frame.copy()
    met_path = outd / "robustness_metrics.csv"
    metrics_out.round(4).to_csv(met_path, index=False, encoding="utf-8-sig")

    # ---------- 5. 报告 ----------
    lines = [
        "# 稳健性检查报告", "",
        f"- 协议版本：{protocol.get('protocol_version', '')}",
        f"- 词典指纹：{protocol.get('dictionary_fingerprint', '')}",
        f"- 分析单元：{n_obs} 个地区—年份观测；{len(doc_r)} 篇地区文档；{len(keywords)} 个关键词",
        "- 判定标准：地区—年份层面的 Spearman 排名相关。≥0.8 视为排序高度一致；0.6–0.8 为中等一致；<0.6 提示口径敏感。",
        "- 说明：以下为敏感性与稳健性诊断，不改变主指标 `topic_per_10k` 的结果；如某项一致性偏低，应在论文中报告并解释。", "",
        "## 一、分布与口径诊断", "",
        f"- 零命中观测占比：{_fmt(zero_share * 100 if zero_share is not None else None, 1)}%",
        f"- 密度偏度（skewness）：{_fmt(skew, 2)}（正值越大右偏越明显；若右偏或零膨胀明显，可补充计数模型/log 变换作敏感性）",
        f"- 报告有效字数与密度的相关：Pearson r={_fmt(len_corr, 3)}；Spearman={_fmt(len_corr_sp, 3)}（若绝对值较大，说明密度部分受报告长度分母影响）",
        "",
        "## 二、替代指标与主指标的一致性（地区—年份层面）", "",
        "| 类型 | 指标口径 | 整体 Spearman | 分年 Spearman 中位数 | 可比年份数 |",
        "|---|---|---|---|---|",
    ]
    if results_rows:
        for r in results_rows:
            lines.append(f"| {r['类型']} | {r['名称']} | {r['整体Spearman']} | {r['分年中位Spearman']} | {r['可比年份数']} |")
    else:
        lines.append("| — | 无可用替代指标 | — | — | — |")
    lines += ["", "## 三、留一关键词敏感性（逐个剔除一个关键词后重新计算密度）", ""]
    if len(loo):
        lines += ["| 关键词 | 命中占比 | 剔除后整体 Spearman | 剔除后分年中位 Spearman |",
                  "|---|---|---|---|"]
        for _, r in loo.head(10).iterrows():
            lines.append(f"| {r['关键词']} | {r['命中占比']:.3f} | {_fmt(r['剔除后整体Spearman'])} | "
                         f"{_fmt(r['剔除后分年中位Spearman'])} |")
        valid_loo = loo["剔除后整体Spearman"].dropna()
        if len(valid_loo):
            lines.append("")
            lines.append(f"- 全部关键词剔除后的整体 Spearman 中位数：{float(valid_loo.median()):.3f}；"
                         f"最低：{float(valid_loo.min()):.3f}（完整表见 `robustness_leave_one_out.csv`）。")
    else:
        lines.append("- 未生成留一关键词检查（缺少关键词证据表或总命中为 0）。")
    lines += ["", "## 四、替代词典敏感性（相近参考词表）", ""]
    if len(dict_df):
        lines += ["| 替代词典 | 词数 | 与主词典重叠 | Jaccard | 整体 Spearman | 分年中位 Spearman |",
                  "|---|---|---|---|---|---|"]
        for _, r in dict_df.iterrows():
            lines.append(f"| {r['替代词典']} | {r['词数']} | {r['与主词典重叠词数']} | {r['Jaccard']} | "
                         f"{_fmt(r['整体Spearman'])} | {_fmt(r['分年中位Spearman'])} |")
        lines.append("")
        lines.append("- 说明：仅当内置参考词表与当前关键词词典的 Jaccard 相似度 ≥ 0.15 且不完全相同时纳入；"
                     "更系统的做法是用窄/中/宽三套词表做全套复算，或结合人工金标准验证。")
    else:
        lines.append("- 未找到与当前关键词相近的内置参考词表，未执行替代词典检查。")
    lines += [
        "", "## 五、解读边界", "",
        "- Spearman 衡量的是地区—年份相对排序的一致性，不是两个指标的数值等价性；一致性高说明结论对口径选择不敏感，"
        "一致性低说明结论依赖具体口径，需在正文中说明主口径选择的理由并报告替代口径结果。",
        "- 本报告是确定性的稳健性诊断，不涉及因果识别；如需因果结论，仍需研究设计支持（如 DID、事件研究、工具变量等）。",
    ]
    report = outd / "robustness_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")

    outputs = [str(met_path), str(report)]
    for p in (outd / "robustness_leave_one_out.csv", outd / "robustness_dictionary_sensitivity.csv"):
        if p.exists():
            outputs.append(str(p))
    status = "warning" if warnings else "ok"
    return {
        "status": status,
        "inputs": [str(doc_path), str(ry_path)] + ([str(ev_path)] if ev_path.exists() else []),
        "outputs": outputs,
        "warnings": warnings,
        "errors": [],
        "can_continue": True,
        "counts": {"observations": n_obs, "docs": len(doc_r), "keywords": len(keywords),
                   "alt_measures": len(results_rows), "alt_dicts": len(dict_rows),
                   "leave_one_out": len(loo)},
    }
