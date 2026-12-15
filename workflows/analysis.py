# -*- coding: utf-8 -*-
"""描述统计、静态图与预设面板模型（statsmodels）。"""
from pathlib import Path
import pandas as pd
import yaml

from workflows.ingest import PROVINCES


def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def run_descriptive(protocol, project_root):
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    figures_dir = outputs_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt = _get_plt()
    panel_path = processed_dir / "province_year_attention.csv"
    if not panel_path.exists():
        return {"status": "error", "inputs": [str(panel_path)], "outputs": [],
                "warnings": [], "errors": ["未找到 province_year_attention.csv，请先生产研究数据"],
                "can_continue": False}
    df = pd.read_csv(panel_path)
    df["year"] = df["year"].astype(int)
    years = list(range(int(protocol["research_scope"]["year_start"]), int(protocol["research_scope"]["year_end"]) + 1))
    provinces = list(protocol.get("research_scope", {}).get("provinces") or PROVINCES)
    expected = len(provinces) * len(years)
    warnings, errors = [], []

    by_year = df.groupby("year")["attention_per_10k"].agg(
        n_provinces="count", mean="mean", median="median", min="min", max="max").reset_index()
    by_year["zero_count"] = df.groupby("year")["keyword_hits"].apply(lambda s: int((s == 0).sum())).values
    by_year["mean"] = by_year["mean"].round(4)
    by_year["median"] = by_year["median"].round(4)
    by_year["min"] = by_year["min"].round(4)
    by_year["max"] = by_year["max"].round(4)
    by_year_path = outputs_dir / "descriptive_by_year.csv"
    by_year.to_csv(by_year_path, index=False, encoding="utf-8-sig")

    by_prov = df.groupby("province").agg(
        n_years=("year", "nunique"), mean=("attention_per_10k", "mean"),
        median=("attention_per_10k", "median"), min=("attention_per_10k", "min"),
        max=("attention_per_10k", "max"), first_year=("year", "min"), last_year=("year", "max")).reset_index()
    for c in ["mean", "median", "min", "max"]:
        by_prov[c] = by_prov[c].round(4)
    by_prov = by_prov.sort_values("mean", ascending=False, kind="mergesort")
    by_prov_path = outputs_dir / "descriptive_by_province.csv"
    by_prov.to_csv(by_prov_path, index=False, encoding="utf-8-sig")

    # 图1 年度均值/中位数
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(by_year["year"], by_year["mean"], marker="o", lw=2, label="均值")
    ax.plot(by_year["year"], by_year["median"], marker="s", lw=2, ls="--", label="中位数")
    ax.set_xlabel("年份")
    ax.set_ylabel("AI 政策注意力（每万字）")
    ax.set_title("省级 AI 政策注意力：年度均值与中位数")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig1 = figures_dir / "fig1_trend.png"
    plt.savefig(fig1, dpi=160, bbox_inches="tight")
    plt.close()

    # 图2 最新年份排序
    latest = 2024 if 2024 in set(df["year"]) else int(df["year"].max())
    rank_df = df[df["year"] == latest].sort_values("attention_per_10k", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.barh(rank_df["province"], rank_df["attention_per_10k"], color="#1f5f8b")
    ax.set_xlabel("AI 政策注意力（每万字）")
    ax.set_title(f"{latest} 年省级 AI 政策注意力排序")
    plt.tight_layout()
    fig2 = figures_dir / f"fig2_ranking_{latest}.png"
    plt.savefig(fig2, dpi=160, bbox_inches="tight")
    plt.close()

    # 图3 省×年热力图
    heat = df.pivot_table(index="province", columns="year", values="attention_per_10k", aggfunc="first")
    order = df.groupby("province")["attention_per_10k"].mean().sort_values(ascending=False).index
    heat = heat.reindex(order)
    fig, ax = plt.subplots(figsize=(10, 12))
    im = ax.imshow(heat.values.astype(float), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels([str(c) for c in heat.columns], rotation=45)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index, fontsize=8)
    ax.set_title("省级 AI 政策注意力热力图（每万字）")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    plt.tight_layout()
    fig3 = figures_dir / "fig3_heatmap.png"
    plt.savefig(fig3, dpi=160, bbox_inches="tight")
    plt.close()

    # 描述性报告（中性措辞，不做因果/显著性判断）
    n_rows = len(df)
    missing_rows = max(expected - n_rows, 0)
    lines = [
        "# 描述性统计报告", "",
        f"- 协议版本：{protocol['protocol_version']}",
        f"- 样本：{df['province'].nunique()} 个省级单位，{df['year'].min()}–{df['year'].max()} 年，{n_rows} 个省份-年份观测",
        f"- 理论省份-年份格数：{expected}；缺失：{missing_rows}（缺失不填 0）",
        "- 口径：关键词密度 = 关键词命中次数 / 有效正文字数 × 10000（窄边界词典，见协议）", "",
        "## 年度统计", "",
        "| 年份 | 省份数 | 均值 | 中位数 | 最小值 | 最大值 | 零命中省份数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in by_year.iterrows():
        lines.append(f"| {int(r['year'])} | {int(r['n_provinces'])} | {r['mean']} | {r['median']} | "
                     f"{r['min']} | {r['max']} | {int(r['zero_count'])} |")
    lines += [
        "", "## 说明", "",
        "- 以上仅报告样本均值、中位数、极值与零命中数量，不对趋势或省际差异作显著性/因果判断。",
        "- 具体如何解释这些描述性结果，由研究者结合研究问题完成。",
        "- 缺失语料不填 0；未命中关键词且文本有效的观测记为 0。",
        "- 关键词词典由旧项目窄边界词典沿用；当前未完成人工金标准验证，结果应视为规则基线的文本表述测量。",
        "", "## 输出文件", "",
        "- `descriptive_by_year.csv`、`descriptive_by_province.csv`",
        "- `figures/fig1_trend.png`、`fig2_ranking_<年份>.png`、`fig3_heatmap.png`",
    ]
    report_path = outputs_dir / "descriptive_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "status": "ok" if n_rows else "error",
        "inputs": [str(panel_path)],
        "outputs": [str(by_year_path), str(by_prov_path), str(fig1), str(fig2), str(fig3), str(report_path)],
        "warnings": warnings, "errors": errors if n_rows else ["省份—年份面板为空"],
        "can_continue": n_rows > 0,
        "counts": {"rows": n_rows, "provinces": int(df["province"].nunique()), "missing_rows": missing_rows},
    }


def run_models(protocol, model_cfg_path, project_root):
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    model_cfg_path = Path(model_cfg_path)
    if not model_cfg_path.is_absolute():
        model_cfg_path = root / model_cfg_path
    warnings, errors = [], []
    if not model_cfg_path.exists():
        return {"status": "error", "inputs": [str(model_cfg_path)], "outputs": [],
                "warnings": [], "errors": [f"模型配置不存在：{model_cfg_path}"], "can_continue": False}
    cfg = yaml.safe_load(model_cfg_path.read_text(encoding="utf-8"))
    models = cfg.get("models", [])
    ready_path = processed_dir / "analysis_ready_panel.csv"
    report_path = outputs_dir / "model_results.md"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if not ready_path.exists():
        required = sorted({p for m in models for p in m.get("predictors", [])})
        msg = (
            "# 预设面板模型结果\n\n"
            "- 状态：**等待外部统计数据**\n"
            f"- 缺少：`{ready_path}`\n"
            "- 需要的外部列至少包括：`province`、`year` 以及预设变量："
            + (", ".join(f"`{p}`" for p in required) if required else "（配置未列出自变量）") + "\n"
            "- 未使用伪造数据；未插值、未填 0；外部数据到位后重新运行即可。\n"
        )
        report_path.write_text(msg, encoding="utf-8")
        return {"status": "waiting_data", "inputs": [str(model_cfg_path), str(ready_path)],
                "outputs": [str(report_path)],
                "warnings": ["外部统计数据未提供，预设面板模型未运行"], "errors": [],
                "can_continue": True, "counts": {"models_run": 0}}

    import statsmodels.formula.api as smf
    df = pd.read_csv(ready_path)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    results_summary, result_files = [], []
    result_lines = ["# 预设面板模型结果", "",
                    f"- 模型配置：`{model_cfg_path.name}`（{cfg.get('model_version', '')}）",
                    "- 解释边界：以下系数为设定条件下的**统计关联**，不代表因果效应；"
                    "未根据显著性自动增删变量、样本或模型。", ""]
    for m in models:
        mid = m.get("id", "model")
        outcome = m.get("outcome", "attention_per_10k")
        predictors = list(m.get("predictors", []))
        fixed_effects = list(m.get("fixed_effects", ["province", "year"]))
        cluster = m.get("cluster", "province")
        needed = [outcome] + predictors + fixed_effects + [cluster]
        missing_cols = [c for c in dict.fromkeys(needed) if c not in df.columns]
        if missing_cols:
            warnings.append(f"{mid}：缺少列 {missing_cols}，已跳过")
            result_lines += [f"## {mid}", "", f"- 状态：等待数据；缺少列：{', '.join(missing_cols)}", ""]
            continue
        sub = df.dropna(subset=list(dict.fromkeys(needed))).copy()
        dropped = len(df) - len(sub)
        if len(sub) == 0 or sub[cluster].nunique() < 2 or sub["year"].nunique() < 2:
            warnings.append(f"{mid}：有效样本不足，未估计")
            result_lines += [f"## {mid}", "", "- 状态：有效样本不足，未估计。", ""]
            continue
        rhs = predictors + [f"C({fe})" for fe in fixed_effects]
        formula = f"{outcome} ~ " + " + ".join(rhs)
        try:
            fit = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster]})
        except Exception as e:
            errors.append(f"{mid}：估计失败 ({type(e).__name__}: {e})")
            result_lines += [f"## {mid}", "", f"- 状态：估计失败：{e}", ""]
            continue
        ci = fit.conf_int()
        table = pd.DataFrame({
            "term": fit.params.index,
            "coef": fit.params.values,
            "std_err": fit.bse.values,
            "ci_lower": ci[0].values,
            "ci_upper": ci[1].values,
            "p_value": fit.pvalues.values,
        })
        for c in ["coef", "std_err", "ci_lower", "ci_upper", "p_value"]:
            table[c] = table[c].astype(float).round(6)
        res_path = outputs_dir / f"model_results_{mid}.csv"
        table.to_csv(res_path, index=False, encoding="utf-8-sig")
        result_files.append(str(res_path))
        results_summary.append({"id": mid, "n": int(fit.nobs), "provinces": int(sub[cluster].nunique()),
                                "years": int(sub["year"].nunique()), "dropped": int(dropped)})
        result_lines += [
            f"## {mid}", "", m.get("description", ""), "",
            f"- 公式：`{formula}`",
            f"- 聚类标准误：按 `{cluster}` 聚类",
            f"- 样本量：{int(fit.nobs)}；省份数：{int(sub[cluster].nunique())}；年份数：{int(sub['year'].nunique())}；因缺失剔除：{dropped} 行",
            f"- R²：{fit.rsquared:.4f}；Adj. R²：{fit.rsquared_adj:.4f}", "",
            "| 变量 | 系数 | 聚类SE | 95%CI下限 | 95%CI上限 | p值 |",
            "|---|---|---|---|---|---|",
        ]
        for _, r in table.iterrows():
            if str(r["term"]).startswith("C("):
                continue
            result_lines.append(f"| {r['term']} | {r['coef']:.4f} | {r['std_err']:.4f} | "
                                f"{r['ci_lower']:.4f} | {r['ci_upper']:.4f} | {r['p_value']:.4f} |")
        result_lines += ["", "> 固定效应项（C(province)、C(year)）已估计但未在表中逐项展开；完整结果见对应 CSV。", ""]
    if warnings:
        result_lines += ["## 警告", ""] + [f"- {w}" for w in warnings]
    if errors:
        result_lines += ["## 错误", ""] + [f"- {e}" for e in errors]
    report_path.write_text("\n".join(result_lines), encoding="utf-8")

    if results_summary:
        status = "ok" if not warnings and not errors else "warning"
    elif warnings and not errors:
        status = "waiting_data"
    else:
        status = "error" if errors else "waiting_data"
    return {"status": status, "inputs": [str(model_cfg_path), str(ready_path)],
            "outputs": [str(report_path)] + result_files,
            "warnings": warnings, "errors": errors, "can_continue": True,
            "counts": {"models_run": len(results_summary), "details": results_summary}}
