# -*- coding: utf-8 -*-
"""导出可复现研究包（目录 + 固定时间戳 ZIP）与中性研究总结模板。"""
import shutil, zipfile
from pathlib import Path
import pandas as pd

from workflows import state as run_state


def _copy_if_exists(src: Path, dst: Path):
    if src.exists() and src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def _copy_configs(root: Path, pkg: Path, protocol: dict, protocol_path=None):
    """只打包当前项目的协议配置（不再整目录拷贝 configs，避免带出其他项目/用户配置）。"""
    cfg_dir = pkg / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    proto_name = None
    p = Path(protocol_path) if protocol_path else None
    if p is not None and p.is_file():
        shutil.copy2(p, cfg_dir / p.name)
        proto_name = p.name
        copied += 1
        # 若存在该协议的历史修订快照，一并归档
        hist_dir = p.parent / "history" / p.stem
        if hist_dir.is_dir():
            for snap in sorted(hist_dir.glob("*.yaml")):
                _copy_if_exists(snap, cfg_dir / "history" / p.stem / snap.name)
                copied += 1
    else:
        fallback = root / "configs" / "research_protocol_v1.yaml"
        if _copy_if_exists(fallback, cfg_dir / fallback.name):
            proto_name = fallback.name
            copied += 1
    model_cfg = root / "configs" / "preregistered_models_v1.yaml"
    if _copy_if_exists(model_cfg, cfg_dir / model_cfg.name):
        copied += 1
    if proto_name is None:
        proto_name = "research_protocol_v1.yaml"
    return copied, proto_name


def run_export(protocol, project_root, protocol_path=None):
    root = Path(project_root).resolve()
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    processed_dir = root / protocol["outputs"]["processed_dir"]
    pkg = outputs_dir / "research_package"
    zip_path = outputs_dir / "research_package.zip"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True, exist_ok=True)

    copied = 0
    # 配置：仅当前研究协议 + 模型配置
    n_cfg, proto_name = _copy_configs(root, pkg, protocol, protocol_path)
    copied += n_cfg

    # 处理后数据
    data_files = ["corpus_manifest.csv", "province_year_attention.csv", "central_attention.csv",
                  "keyword_evidence.csv", "analysis_ready_panel.csv", "external_panel_clean.csv",
                  "doc_metrics.csv", "region_year_metrics.csv", "topic_evidence.csv"]
    for name in data_files:
        if _copy_if_exists(processed_dir / name, pkg / "data" / "processed" / name):
            copied += 1
    ext_dir = root / protocol["external_data"]["dir"]
    ext_copied = 0
    if ext_dir.is_dir():
        for p in sorted(ext_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".csv", ".xlsx", ".md"):
                if _copy_if_exists(p, pkg / "data" / "external" / p.name):
                    copied += 1
                    ext_copied += 1
    # 输出表/图/报告
    output_files = ["descriptive_by_year.csv", "descriptive_by_province.csv", "descriptive_by_region.csv",
                    "descriptive_by_region_year.csv", "descriptive_top_docs.csv", "descriptive_report.md",
                    "data_quality_report.md",
                    "external_merge_report.md", "model_results.md", "association_results.md",
                    "association_correlations.csv", "association_model.csv", "ai_interpretation.md",
                    "external_variable_profile.csv", "external_unmatched.csv", "coverage_matrix.csv",
                    "manual_review.csv", "run_log.json", "run_state.json",
                    "association_fit.json",
                    "robustness_metrics.csv", "robustness_leave_one_out.csv",
                    "robustness_dictionary_sensitivity.csv", "robustness_report.md",
                    "validation_sample.csv", "validation_scored.csv", "validation_report.md"]
    for name in output_files:
        if _copy_if_exists(outputs_dir / name, pkg / "outputs" / name):
            copied += 1
    for p in sorted(outputs_dir.glob("model_results_*.csv")):
        if _copy_if_exists(p, pkg / "outputs" / p.name):
            copied += 1
    figures_dir = outputs_dir / "figures"
    if figures_dir.exists():
        for p in sorted(figures_dir.glob("*")):
            if p.is_file() and _copy_if_exists(p, pkg / "outputs" / "figures" / p.name):
                copied += 1

    # 过期提示：任何步骤结果与当前协议/输入不一致时在包内留下醒目警告
    stale_steps = []
    try:
        states = run_state.step_states(protocol, root)
        stale_steps = [k for k, v in states.items() if v.get("stale")]
    except Exception:
        states = {}
    if stale_steps:
        (pkg / "STALE_WARNING.md").write_text(
            "# 警告：研究包含有过期结果\n\n"
            "以下步骤的结果是基于旧版关键词/语料/上游结果计算的，与当前协议不一致：\n\n"
            + "\n".join(f"- `{s}`" for s in stale_steps)
            + "\n\n请重新运行这些步骤后再导出，或在使用本包数据时明确注明。\n",
            encoding="utf-8")

    # 事实性信息（不含解释性结论）
    is_generic = protocol.get("mode") == "generic"
    topic = protocol.get("topic", {}) or {}
    panel_path = processed_dir / "province_year_attention.csv"
    n_rows, year_min, year_max, n_prov = 0, "", "", 0
    if is_generic:
        doc_path = processed_dir / "doc_metrics.csv"
        if doc_path.exists():
            df = pd.read_csv(doc_path)
            n_rows = len(df)
            years = pd.to_numeric(df["year"], errors="coerce").dropna() if "year" in df.columns else pd.Series(dtype=float)
            year_min = int(years.min()) if len(years) else ""
            year_max = int(years.max()) if len(years) else ""
            if "region" in df.columns:
                n_prov = int((df["region"].fillna("").astype(str).str.strip() != "").sum())
        external_status = "不适用（通用议题模式）"
        sample_facts = (f"- 分析文档数（文档级观测）：{n_rows}\n"
                        f"- 带地区标签的文档数：{n_prov}\n"
                        f"- 年份范围：{year_min}–{year_max}（没有年份标签的文档不参与年度统计）\n"
                        f"- 外部统计数据：{external_status}")
        data_dir_line = "- `data/processed/`：语料清单、文档级主题测量、地区—年份汇总（如有）、主题关键词证据"
        sample_template_facts = (f"- 分析文档数：{n_rows}；带地区标签文档：{n_prov}；年份范围：{year_min}–{year_max}\n"
                                 f"- 外部统计数据：{external_status}\n"
                                 "- 语料质量、缺失与异常：见 `outputs/data_quality_report.md`")
        measure_lines = (f"- 主指标：主题词密度 = 关键词命中次数 / 有效正文字数 × 10000\n"
                         f"- 议题：{protocol.get('topic', {}).get('name', '')}；关键词 {len(protocol.get('keywords') or [])} 个\n"
                         f"- 词典来源：{protocol.get('topic', {}).get('dictionary_source', '')}\n"
                         f"- 清洗与匹配规则：见 `configs/{proto_name}`\n"
                         "- 测量边界：规则基线，未完成人工金标准验证；测量的是文本表述，不是政策绩效")
        model_template_text = ("## 五、关联因素分析结果（待研究者解释）\n"
                               "待研究者根据 `outputs/association_results.md`、`association_correlations.csv`、"
                               "`association_model.csv` 填写。只能解释为探索性统计关联，不自动写为因果效应。")
        descriptive_files = "`outputs/descriptive_by_region_year.csv`、`outputs/descriptive_top_docs.csv`"
        protocol_note = ("本包 `configs/` 中为本次导出时的协议副本。复现时请把该协议文件放回项目 `configs/topics/` "
                         "（或对应目录）后再运行；若协议在导出后又被修改，历史修订见 `configs/history/`。")
    else:
        if panel_path.exists():
            df = pd.read_csv(panel_path)
            n_rows = len(df)
            n_prov = int(df["province"].nunique()) if n_rows else 0
            year_min = int(df["year"].min()) if n_rows else ""
            year_max = int(df["year"].max()) if n_rows else ""
        external_status = "已提供" if (processed_dir / "analysis_ready_panel.csv").exists() else "未提供（等待数据）"
        sample_facts = (f"- 省级面板观测数：{n_rows}\n"
                        f"- 覆盖省级单位：{n_prov}\n"
                        f"- 年份范围：{year_min}–{year_max}\n"
                        f"- 外部统计数据：{external_status}")
        data_dir_line = "- `data/processed/`：语料清单、省份—年份注意力数据、关键词证据、融合面板（如有）"
        sample_template_facts = (f"- 省级面板观测数：{n_rows}；省级单位：{n_prov}；年份：{year_min}–{year_max}\n"
                                 f"- 外部统计数据：{external_status}\n"
                                 "- 语料质量、缺失与异常：见 `outputs/data_quality_report.md`")
        measure_lines = (f"- 主指标：关键词密度 = 关键词命中次数 / 有效正文字数 × 10000\n"
                         f"- 词典来源：{protocol.get('topic', {}).get('dictionary_source', '')}\n"
                         f"- 清洗与匹配规则：见 `configs/{proto_name}`\n"
                         "- 测量边界：规则基线，未完成人工金标准验证；测量的是文本表述，不是政策绩效")
        model_template_text = ("## 五、面板模型结果（待研究者解释）\n"
                               "待研究者根据 `outputs/model_results.md`（如已运行）填写。只能解释为设定条件下的统计关联，不自动写为因果效应。")
        descriptive_files = "`outputs/descriptive_by_year.csv`、`outputs/descriptive_by_province.csv` 与 `outputs/figures/`"
        protocol_note = "本包 `configs/` 中为本次导出时的协议副本。"

    primary_formula = ("topic_per_10k = keyword_hits / effective_char_count * 10000" if is_generic
                       else "attention_per_10k = keyword_hits / effective_char_count * 10000")
    hypotheses_text = (protocol.get("topic", {}) or {}).get("hypotheses", "") or ""
    readme = f"""# 可复现研究包说明

## 研究主题
{protocol.get('topic', {}).get('name', '')}

## 研究问题与假设（预注册记录）
- 研究问题：{protocol.get('topic', {}).get('research_question', '') or '（未填写）'}
- 研究假设：{hypotheses_text or '（未填写）'}

## 协议
- 协议版本：{protocol['protocol_version']}
- 词典指纹：{protocol.get('dictionary_fingerprint', '')}
- 主指标：`{primary_formula}`
- 关键词来源：{protocol.get('topic', {}).get('dictionary_source', '')}
- 有效正文字数：{protocol.get('cleaning', {}).get('effective_char_rule', '')}

## 数据概况（事实性统计）
{sample_facts}

## 目录
- `configs/`：本次导出时的研究协议副本（`{proto_name}`）与预设模型配置
{data_dir_line}
- `data/external/`：外部统计数据文件与来源口径说明（如有）
- `outputs/`：描述统计表、图、模型结果、质量报告、运行日志
- `研究总结模板.md`：待研究者填写解释与结论的模板

## 复现方式
{protocol_note}

```bash
python main.py --config configs/{proto_name} --all
```

相同输入、协议配置与代码下，核心 CSV 应可复算；时间戳记录在 `outputs/run_log.json`，各步骤状态与指纹记录在 `outputs/run_state.json`。
若包内存在 `STALE_WARNING.md`，说明部分结果早于当前协议/输入，请先重新运行对应步骤。

## 边界
- 本包提供的是可检查的文本测量数据与分析结果，不包含因果结论。
- 关键词规则基线尚未完成人工金标准验证；新议题需要重新验证词典与测量效度。
- 面板模型结果为设定条件下的统计关联，不代表因果效应。
"""
    (pkg / "README_research_package.md").write_text(readme, encoding="utf-8")

    template = f"""# 研究总结模板（请研究者填写）

## 一、研究问题与研究假设
{topic.get("research_question", "") or "待研究者解释。"}
{hypotheses_text if hypotheses_text else "研究假设：待研究者补充。"}

## 二、数据与样本（事实）
{sample_template_facts}

## 三、测量方法（事实）
{measure_lines}

## 四、描述性结果（待研究者解释）
待研究者根据 {descriptive_files} 填写。不要超出数据能支持的范围。

{model_template_text}

## 六、局限
- 关键词词典为规则基线，存在漏检/误收；
- “每万字”分母与清洗规则见协议；
- 缺失语料不填 0；
- 外部变量、模型设定与样本选择均需在论文中完整披露。

## 七、结论
待研究者解释。
"""
    (pkg / "研究总结模板.md").write_text(template, encoding="utf-8")

    # 固定时间戳 ZIP，保证同输入下字节稳定
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                arc = p.relative_to(pkg).as_posix()
                zi = zipfile.ZipInfo(arc, date_time=(1980, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                z.writestr(zi, p.read_bytes())
    warnings = []
    if stale_steps:
        warnings.append("部分步骤结果已过期（详见研究包内 STALE_WARNING.md）")
    return {
        "status": "warning" if stale_steps else "ok",
        "inputs": [str(processed_dir), str(outputs_dir)],
        "outputs": [str(pkg), str(zip_path)],
        "warnings": warnings, "errors": [], "can_continue": True,
        "counts": {"files_copied": copied, "config_files": n_cfg,
                   "package_files": len([p for p in pkg.rglob("*") if p.is_file()]),
                   "zip_files": len(zipfile.ZipFile(zip_path).namelist()),
                   "stale_steps": len(stale_steps)},
    }
