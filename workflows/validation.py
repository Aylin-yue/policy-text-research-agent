# -*- coding: utf-8 -*-
"""测量效度的人工金标准验证：分层抽样导出标注表 → 导入人工标注 → 一致性指标（Kappa / P-R-F1）。"""
import hashlib
from pathlib import Path

import pandas as pd

SAMPLE_COLS = ["doc_id", "region", "year", "file_name", "sample_stratum",
               "keyword_hits", "effective_char_count", "topic_per_10k", "mentioned",
               "doc_sha256", "human_is_topic", "human_note"]
TRUTHY = {"1", "1.0", "1.0", "true", "yes", "y", "是", "相关", "议题"}
FALSY = {"0", "0.0", "false", "no", "n", "否", "不相关", "无关"}


def _sample_paths(protocol, root):
    outd = Path(root).resolve() / protocol["outputs"]["outputs_dir"]
    outd.mkdir(parents=True, exist_ok=True)
    return outd / "validation_sample.csv", outd / "validation_report.md", outd / "validation_scored.csv"


def _parse_human(v):
    if pd.isna(v):
        return None
    if isinstance(v, (bool, int, float)):
        if isinstance(v, float) and pd.isna(v):
            return None
        return 1 if float(v) != 0 else 0
    s = str(v).strip().lower()
    if s in TRUTHY:
        return 1
    if s in FALSY:
        return 0
    return None


def build_validation_sample(protocol, root, n_docs=30, seed="validation_v1"):
    """从文档测量结果中分层（提及 / 未提及）确定性地抽取标注样本。

    返回 dict：status, outputs, counts, warnings, errors。
    """
    root = Path(root).resolve()
    doc_path = root / protocol["outputs"]["processed_dir"] / "doc_metrics.csv"
    if not doc_path.exists():
        return {"status": "error", "inputs": [str(doc_path)], "outputs": [],
                "warnings": [], "errors": ["未找到 doc_metrics.csv，请先完成文本测量"],
                "can_continue": False}
    doc = pd.read_csv(doc_path)
    if not len(doc):
        return {"status": "error", "inputs": [str(doc_path)], "outputs": [],
                "warnings": [], "errors": ["doc_metrics.csv 为空"], "can_continue": False}
    if "sample_group" in doc.columns:
        doc = doc[doc["sample_group"] != "central"].copy()
    if not len(doc):
        doc = pd.read_csv(doc_path)

    def _h(doc_id):
        return hashlib.sha1(f"{seed}:{doc_id}".encode("utf-8")).hexdigest()

    doc["_sort_key"] = doc["doc_id"].astype(str).map(_h)
    doc["_mentioned"] = pd.to_numeric(doc.get("mentioned"), errors="coerce").fillna(0).astype(int)
    n_docs = max(4, int(n_docs))
    half = n_docs // 2
    pos = doc[doc["_mentioned"] == 1].sort_values("_sort_key")
    neg = doc[doc["_mentioned"] == 0].sort_values("_sort_key")
    take_pos = pos.head(half)
    take_neg = neg.head(n_docs - len(take_pos))
    if len(take_pos) + len(take_neg) < n_docs:
        rest = doc[~doc["doc_id"].isin(pd.concat([take_pos, take_neg])["doc_id"])].sort_values("_sort_key")
        take_neg = pd.concat([take_neg, rest.head(n_docs - len(take_pos) - len(take_neg))])
    sample = pd.concat([take_pos, take_neg]).copy()
    sample["sample_stratum"] = sample["_mentioned"].map({1: "命中关键词", 0: "未命中关键词"})
    for c in SAMPLE_COLS:
        if c not in sample.columns:
            sample[c] = ""
    sample["human_is_topic"] = ""
    sample["human_note"] = ""
    out = sample[SAMPLE_COLS].sort_values(["sample_stratum", "doc_id"]).reset_index(drop=True)
    sample_path, _report, _scored = _sample_paths(protocol, root)
    out.to_csv(sample_path, index=False, encoding="utf-8-sig")
    return {
        "status": "ok",
        "inputs": [str(doc_path)],
        "outputs": [str(sample_path)],
        "warnings": [],
        "errors": [],
        "can_continue": True,
        "counts": {"sampled_docs": len(out), "available_docs": len(doc),
                   "strata_hit": int((out["sample_stratum"] == "命中关键词").sum()),
                   "strata_no_hit": int((out["sample_stratum"] == "未命中关键词").sum())},
    }


def _kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    if n == 0:
        return None
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    if abs(1 - pe) < 1e-12:
        return None
    return (po - pe) / (1 - pe)


def _div(a, b):
    return float(a) / b if b else None


def evaluate_validation(protocol, root, df=None):
    """用人工标注评估关键词法（mentioned）的准确率/精确率/召回率/F1 与 Cohen's Kappa。"""
    root = Path(root).resolve()
    sample_path, report_path, scored_path = _sample_paths(protocol, root)
    if df is None:
        if not sample_path.exists():
            return {"status": "error", "inputs": [str(sample_path)], "outputs": [],
                    "warnings": [], "errors": ["尚未生成标注样本，请先点击“生成验证样本”"],
                    "can_continue": False}
        df = pd.read_csv(sample_path)
    else:
        df = pd.DataFrame(df)
    if not len(df):
        return {"status": "error", "inputs": [str(sample_path)], "outputs": [],
                "warnings": [], "errors": ["标注样本为空"], "can_continue": False}
    if "human_is_topic" not in df.columns:
        return {"status": "error", "inputs": [str(sample_path)], "outputs": [],
                "warnings": [], "errors": ["上传文件缺少 human_is_topic 列（1=人工判定讨论该议题，0=不讨论）"],
                "can_continue": False}
    human = df["human_is_topic"].map(_parse_human)
    pred = pd.to_numeric(df.get("mentioned"), errors="coerce").fillna(0).astype(int)
    valid_mask = human.notna()
    n_blank = int((~valid_mask).sum())
    if int(valid_mask.sum()) == 0:
        return {"status": "error", "inputs": [str(sample_path)], "outputs": [],
                "warnings": [], "errors": ["human_is_topic 列没有有效标注（请填写 1 或 0）"],
                "can_continue": False}
    h = human[valid_mask].astype(int)
    p = pred[valid_mask]
    tp = int(((h == 1) & (p == 1)).sum())
    fp = int(((h == 0) & (p == 1)).sum())
    fn = int(((h == 1) & (p == 0)).sum())
    tn = int(((h == 0) & (p == 0)).sum())
    n = tp + fp + fn + tn
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision and recall) else (0.0 if (precision is not None and recall is not None) else None)
    accuracy = _div(tp + tn, n)
    kappa = _kappa(tp, fp, fn, tn)

    warnings = []
    if n_blank:
        warnings.append(f"有 {n_blank} 行 human_is_topic 为空白，已忽略不计入指标")
    if n < 10:
        warnings.append(f"有效标注仅 {n} 条，一致性指标不稳定，建议标注 ≥ 30 条")
    if kappa is not None and kappa < 0.4:
        warnings.append(f"Cohen's Kappa={kappa:.2f} 较低，词典法测量与人工判断一致性不足，需检查词典口径")

    scored = df[valid_mask].copy()
    scored["human_is_topic_parsed"] = h.values
    scored["predicted_mentioned"] = p.values
    scored["agreement"] = (h.values == p.values).astype(int)
    scored.to_csv(scored_path, index=False, encoding="utf-8-sig")

    def _f(v):
        return "—" if v is None else f"{v:.3f}"

    if kappa is None:
        k_interpret = "无法计算（人工与预测完全一致导致期望一致率=1，或样本不足）"
    elif kappa < 0.2:
        k_interpret = "轻微一致（slight）"
    elif kappa < 0.4:
        k_interpret = "一般一致（fair）"
    elif kappa < 0.6:
        k_interpret = "中等一致（moderate）"
    elif kappa < 0.8:
        k_interpret = "较高一致（substantial）"
    else:
        k_interpret = "高度一致（almost perfect）"

    lines = [
        "# 测量验证报告（人工金标准）", "",
        f"- 协议版本：{protocol.get('protocol_version', '')}",
        f"- 词典指纹：{protocol.get('dictionary_fingerprint', '')}",
        f"- 议题：{protocol.get('topic', {}).get('name', '')}",
        f"- 有效标注样本量：{n}（空白/无效行 {n_blank} 行已忽略）",
        "- 对照设定：人工判定 `human_is_topic`（1=该文档确实讨论本议题，0=不讨论） vs 关键词法 `mentioned`（至少命中一个关键词=1）",
        "- 指标含义：精确率=关键词判为相关中文档确实相关的比例；召回率=人工判定相关中被关键词法找出的比例；"
        "Kappa 扣除随机一致后的信度，通常 0.4–0.6 中等、0.6–0.8 较高。", "",
        "## 混淆矩阵", "",
        "| | 人工=1（相关） | 人工=0（不相关） |",
        "|---|---|---|",
        f"| 关键词法=1（命中） | {tp}（TP） | {fp}（FP，误收） |",
        f"| 关键词法=0（未命中） | {fn}（FN，漏检） | {tn}（TN） |", "",
        "## 一致性指标", "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 准确率 Accuracy | {_f(accuracy)} |",
        f"| 精确率 Precision | {_f(precision)} |",
        f"| 召回率 Recall | {_f(recall)} |",
        f"| F1 | {_f(f1)} |",
        f"| Cohen's Kappa | {_f(kappa)}（{k_interpret}） |", "",
    ]
    disagreements = scored[scored["agreement"] == 0]
    lines += ["## 不一致样本（最多列 10 条，用于检查词典口径）", ""]
    if len(disagreements):
        lines += ["| doc_id | 地区 | 年份 | 每万字密度 | 命中次数 | 人工 | 关键词法 | 备注 |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in disagreements.head(10).iterrows():
            dens = pd.to_numeric(pd.Series([r.get("topic_per_10k")]), errors="coerce").iloc[0]
            dens_txt = "—" if pd.isna(dens) else f"{float(dens):.2f}"
            lines.append(f"| {r.get('doc_id', '')} | {r.get('region', '')} | {r.get('year', '')} | {dens_txt} | "
                         f"{r.get('keyword_hits', '')} | {int(r.get('human_is_topic_parsed', 0))} | "
                         f"{int(r.get('predicted_mentioned', 0))} | {r.get('human_note', '') if not pd.isna(r.get('human_note', '')) else ''} |")
        lines.append("")
        lines.append(f"- 共 {len(disagreements)} 条不一致：误收（FP）{fp} 条（关键词命中但人工判无关，可能是否定/语境/多义词）；"
                     f"漏检（FN）{fn} 条（关键词未命中但人工判相关，可能是同义表述或词典覆盖不足）。")
        lines.append("- 建议：针对 FP 补充排除规则或规范口径说明；针对 FN 补充同义关键词并记录词典修订（会生成新协议版本）。")
    else:
        lines.append("- 无。")
    lines += [
        "", "## 说明与边界", "",
        "- 本验证针对文档级“是否讨论该议题”的判定，用于评估关键词词典的构念效度；不等于对密度指标大小的检验。",
        "- 人工标注应依据协议中的口径说明（topic.definition）进行；建议由两名标注者独立标注并报告标注者间一致性。",
        "- 该报告属于测量效度证据，应随研究包一并导出并在方法部分披露。",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    counts = {"annotated_docs": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
              "accuracy": round(accuracy, 4) if accuracy is not None else None,
              "precision": round(precision, 4) if precision is not None else None,
              "recall": round(recall, 4) if recall is not None else None,
              "f1": round(f1, 4) if f1 is not None else None,
              "kappa": round(kappa, 4) if kappa is not None else None}
    return {
        "status": "warning" if warnings else "ok",
        "inputs": [str(sample_path)],
        "outputs": [str(report_path), str(scored_path)],
        "warnings": warnings,
        "errors": [],
        "can_continue": True,
        "counts": counts,
    }
