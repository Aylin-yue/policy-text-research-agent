# -*- coding: utf-8 -*-
"""Streamlit 界面：通用政策文本研究 Agent。"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from workflows import generic as generic_flow
from workflows import llm, protocols, reporting, resources
from workflows.agent import ResearchWorkflowAgent, STEP_ORDER, STEP_LABELS

ROOT = Path(__file__).resolve().parent
NEW_OPTION = "＋ 新建研究"

st.set_page_config(page_title="政策文本研究 Agent", layout="wide")
st.markdown("""
<style>
.block-container { padding-top: 2rem; padding-bottom: 3.2rem; max-width: 1280px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; margin-bottom: 0.25rem; }
.stTabs [data-baseweb="tab"] { padding: 8px 14px; border-radius: 10px 10px 0 0; background-color: #f3f6fa; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { background-color: #e8f3ff; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.15rem; }
div[class*="st-key-result_card_"] {
    background-color: #eaf4ff; border: 1px solid #b8d9ff; border-left: 6px solid #2f80ed;
    border-radius: 12px; padding: 16px 20px; margin: 4px 0 16px 0; line-height: 1.6;
}
div[class*="st-key-result_card_"] h3 { color: #174a7c; margin-top: 0; margin-bottom: 0.6rem; }
div[class*="st-key-result_card_"] h4 { color: #174a7c; margin: 0.9rem 0 0.35rem 0; font-size: 1.02rem; }
div[class*="st-key-result_card_"] p, div[class*="st-key-result_card_"] li { color: #16324a; }
div[class*="st-key-result_card_"] ul { margin-top: 0.15rem; margin-bottom: 0.55rem; padding-left: 1.25rem; }
div[class*="st-key-result_card_"] li { margin-bottom: 0.22rem; }
div[class*="st-key-result_card_factors"],
div[class*="st-key-result_card_pair"],
div[class*="st-key-result_card_factors_detail"] {
    max-height: 540px; overflow-y: auto; padding-right: 14px; scrollbar-width: thin;
}
</style>
""", unsafe_allow_html=True)

# 在创建/删除项目后的下一次刷新中、widget 创建前重置状态
if st.session_state.pop("_pending_reset_widgets", False):
    for _k in list(st.session_state.keys()):
        if _k.startswith("delete_confirm_"):
            st.session_state.pop(_k, None)
    for _k in ["project_selector", "new_topic_name", "new_topic_question", "new_topic_keywords",
               "new_topic_dir", "new_topic_dict_choice", "topic_suggestion", "ai_question", "ai_sample",
               "new_topic_uploader", "new_corpus_mode"]:
        st.session_state.pop(_k, None)


def read_csv(path: Path):
    if path and path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def read_text(path: Path):
    if path and path.exists():
        return path.read_text(encoding="utf-8")
    return None


def current_llm_key():
    return st.session_state.get("deepseek_api_key") or ""


def safe_path_text(value):
    """界面中不展示本机绝对路径（避免泄露用户名等本地信息）。"""
    if not value:
        return ""
    p = Path(str(value))
    if p.is_absolute():
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except Exception:
            return "本地目录"
    return str(value).replace("\\", "/")


COLUMN_CN = {
    "province": "地区", "region": "地区", "year": "年份", "doc_id": "文档编号", "file_name": "文件名",
    "relative_path": "文件路径", "file_sha256": "文件哈希", "doc_sha256": "文件哈希",
    "parser": "解析方式", "raw_char_count": "原始字数", "effective_char_count": "有效字数",
    "parse_status": "解析状态", "include_status": "纳入状态", "issue_type": "问题类型",
    "issue_message": "问题说明", "sample_group": "文本类型", "keyword_hits": "关键词命中次数",
    "topic_per_10k": "每万字密度", "mentioned": "是否提及", "sentence_count": "总句数",
    "topic_sentence_count": "议题句数", "topic_sentence_share": "议题句占比",
    "protocol_version": "协议版本", "n_docs": "文档数", "keyword": "关键词",
    "hit_count": "命中次数", "evidence_sentences": "命中原文", "term": "变量", "coef": "系数",
    "std_err": "标准误", "ci_lower": "95%置信区间下限", "ci_upper": "95%置信区间上限",
    "p_value": "显著性（p值）", "variable": "变量", "n_years": "年份数",
    "median_r": "中位相关系数", "min_r": "最小相关系数", "max_r": "最大相关系数",
    "latest_year": "最新年份", "latest_r": "最新年份相关系数", "latest_p": "最新年份显著性",
    "gdp_per_capita": "人均GDP（万元/人）", "rd_intensity": "研发投入强度（%）",
    "fiscal_per_capita": "人均财政收入（万元/人）", "gdp_per_capita_yuan": "人均GDP（元/人）",
    "population_10k": "年末常住人口（万人）",
    "general_public_budget_revenue_100m": "地方一般公共预算收入（亿元）",
    "rd_expenditure_100m": "研发经费（亿元）", "Intercept": "常数项",
}
STATUS_CN = {
    "ok": "正常", "warning": "有提示", "waiting_data": "等待数据", "error": "出错",
    "not_applicable": "不适用", "skipped": "已跳过", "included": "已纳入",
    "excluded_central": "中央/上级单列", "excluded_duplicate": "重复剔除",
    "excluded_invalid": "无效剔除", "excluded_manual_review": "待人工处理",
    "missing": "缺失", "parse_error": "解析失败", "empty": "空文本", "too_short": "文本过短",
}
SAMPLE_GROUP_CN = {"region": "地区文档", "central": "中央/上级单列"}
OUTPUT_LABELS = {
    "corpus_manifest.csv": "语料清单", "manual_review.csv": "需处理记录",
    "data_quality_report.md": "语料质量报告", "doc_metrics.csv": "文本测量数据",
    "region_year_metrics.csv": "地区—年份数据", "topic_evidence.csv": "关键词证据",
    "external_merge_report.md": "外部数据融合报告", "external_panel_clean.csv": "外部数据表",
    "analysis_ready_panel.csv": "融合后的完整数据", "association_results.md": "差异因素分析报告",
    "association_correlations.csv": "分年度相关表", "association_model.csv": "回归结果",
    "descriptive_report.md": "描述统计报告", "descriptive_by_year.csv": "年度统计",
    "descriptive_by_region_year.csv": "分年度地区排序", "descriptive_top_docs.csv": "高密度文档",
    "research_package": "研究包", "research_package.zip": "研究包（ZIP）",
    "ai_interpretation.md": "解读草稿", "figures": "图表",
}


def show_step_result(res):
    st.write("状态：", STATUS_CN.get(res.get("status"), res.get("status")))
    if res.get("errors"):
        st.error("；".join(res["errors"]))
    if res.get("warnings"):
        st.warning("；".join(res["warnings"]))
    if res.get("outputs"):
        names = []
        for o in res["outputs"]:
            p = Path(o)
            names.append(OUTPUT_LABELS.get(p.name, "结果文件"))
        st.caption("已生成：" + "、".join(dict.fromkeys(names)))


def year_label(v):
    if pd.isna(v):
        return "未标注"
    s = str(v).strip()
    if s in ("", "nan", "None"):
        return "未标注"
    try:
        return str(int(float(s)))
    except Exception:
        return s


def llm_settings_block():
    with st.sidebar.expander("智能层（可选）"):
        status = llm.get_llm_status(current_llm_key() or None)
        st.write("状态：" + ("已启用" if status["configured"] else "未启用"))
        st.caption("不启用也可完成全部测量、对比、关联分析和导出。启用后可用 DeepSeek 生成关键词建议与解读草稿。")
        key_in = st.text_input("本次会话 Key", type="password", key="sb_deepseek_key")
        c1, c2 = st.columns(2)
        if c1.button("启用", key="sb_enable_key"):
            if key_in.strip():
                st.session_state["deepseek_api_key"] = key_in.strip()
                st.rerun()
        if c2.button("清除", key="sb_clear_key"):
            st.session_state.pop("deepseek_api_key", None)
            st.rerun()
        st.caption("也可通过环境变量 DEEPSEEK_API_KEY 配置。")


# ---------------- 侧边栏 ----------------
projects = protocols.list_protocols(ROOT)
project_paths = [p["path"] for p in projects]
project_labels = [p["label"] for p in projects]
active_path = protocols.get_active_protocol_path(ROOT)
if active_path not in project_paths:
    active_path = project_paths[0] if project_paths else None

st.sidebar.title("政策文本研究 Agent")
nav = st.sidebar.radio("导航", ["我的研究", "常用资料库"])

show_new = False
if nav == "我的研究":
    options = project_labels + [NEW_OPTION]
    default_idx = project_paths.index(active_path) if active_path in project_paths else len(options) - 1
    sel = st.sidebar.selectbox("研究项目", options, index=default_idx, key="project_selector")
    if sel == NEW_OPTION:
        show_new = True
    else:
        sel_idx = project_labels.index(sel)
        if project_paths[sel_idx] != protocols.get_active_protocol_path(ROOT):
            protocols.set_active_protocol(ROOT, project_paths[sel_idx])
        active_path = project_paths[sel_idx]
    st.sidebar.caption("新建的研究会保存在此列表中。")

llm_settings_block()

agent = ResearchWorkflowAgent(active_path, project_root=ROOT) if active_path else None
protocol = agent.protocol if agent else None
PROCESSED = ROOT / protocol["outputs"]["processed_dir"] if protocol else None
OUTPUTS = ROOT / protocol["outputs"]["outputs_dir"] if protocol else None
FIGURES = OUTPUTS / "figures" if OUTPUTS else None
topic = protocol.get("topic", {}) if protocol else {}
llm_status = llm.get_llm_status(current_llm_key() or None)

flash = st.session_state.pop("_flash_success", None)
if flash:
    st.success(flash)


# ---------------- 新建研究 ----------------
def render_new_research():
    st.title("新建研究")
    st.caption("填写研究问题与关键词，导入政策文本后创建项目。")

    with st.expander("AI 辅助：生成关键词建议（可选）"):
        if not llm_status["configured"]:
            st.caption("未启用智能层时可直接手工填写关键词。")
        ai_q = st.text_area("研究问题", key="ai_question", height=80)
        ai_sample = st.text_area("样本文本（可选）", key="ai_sample", height=80)
        if st.button("生成建议", key="btn_ai_suggest"):
            if not llm.get_llm_status(current_llm_key() or None)["configured"]:
                st.warning("请先在左侧“智能层”中启用。")
            elif not ai_q.strip():
                st.warning("请先填写研究问题。")
            else:
                try:
                    with st.spinner("正在生成建议…"):
                        st.session_state["topic_suggestion"] = llm.propose_topic(
                            ai_q, ai_sample, api_key=current_llm_key() or None)
                except Exception as e:
                    st.error(f"生成失败：{e}")
        sug = st.session_state.get("topic_suggestion")
        if sug:
            st.markdown("**建议结果（请确认后使用）**")
            st.write(f"- 议题名称：{sug.get('name', '')}")
            st.write(f"- 口径说明：{sug.get('definition', '')}")
            st.write("- 关键词：" + "、".join(sug.get("keywords", [])))
            if sug.get("analysis_plan"):
                st.write("- 分析建议：" + "；".join(sug["analysis_plan"]))
            if sug.get("notes"):
                st.write(f"- 注意事项：{sug['notes']}")
            if st.button("填入下方表单", key="btn_adopt_suggestion"):
                st.session_state["new_topic_name"] = sug.get("name", "")
                st.session_state["new_topic_question"] = sug.get("definition", "") or ai_q
                st.session_state["new_topic_keywords"] = "、".join(sug.get("keywords", []))
                st.rerun()

    for k in ["new_topic_name", "new_topic_question", "new_topic_keywords", "new_topic_dir"]:
        if k not in st.session_state:
            st.session_state[k] = ""

    st.subheader("1. 研究问题与关键词")
    new_name = st.text_input("议题名称", key="new_topic_name")
    new_question = st.text_area("研究问题（可选）", key="new_topic_question", height=80)

    dicts = resources.list_dictionaries(ROOT)
    dc1, dc2 = st.columns([3, 1])
    dict_opts = ["不使用参考词表"] + [f"{d['label']}（{len(d['keywords'])} 词）" for d in dicts]
    chosen = dc1.selectbox("参考词表（可选）", dict_opts, key="new_topic_dict_choice")
    if dc2.button("填入关键词", key="btn_fill_keywords"):
        if chosen != "不使用参考词表":
            idx = dict_opts.index(chosen) - 1
            st.session_state["new_topic_keywords"] = dicts[idx]["keywords_text"]
            st.rerun()
    new_keywords = st.text_area("关键词（至少 1 个，用逗号、顿号或换行分隔）", key="new_topic_keywords", height=110)

    st.subheader("2. 导入政策文本")
    src_options = ["上传文件", "填写本地目录", "使用内置政府工作报告（2015—2025，352 份）"]
    src_mode = st.radio("语料来源", src_options, horizontal=True, key="new_corpus_mode")
    uploaded = None
    corpus_input = ""
    if src_mode == "上传文件":
        uploaded = st.file_uploader("上传政策文本（.md / .txt / .docx / .csv，可多选）",
                                    type=["md", "txt", "docx", "csv"], accept_multiple_files=True,
                                    key="new_topic_uploader")
        st.caption("CSV 每行一篇文本；文本列名可用 text、content 或 正文，也可包含 province/region 与 year 列。")
    elif src_mode == "填写本地目录":
        corpus_input = st.text_input("语料目录", key="new_topic_dir", placeholder="例如：D:/文本数据/reports")
    else:
        ov = resources.corpus_overview(ROOT)
        st.caption(f"内置语料：{ov['files']} 份，{ov['years'][0]}—{ov['years'][1]} 年，{ov['regions']} 个单位（含国务院）。")

    if st.button("创建研究", type="primary", key="btn_create_project"):
        if not uploaded and not corpus_input.strip() and src_mode != src_options[2]:
            st.error("请上传文件、填写本地目录，或选择内置语料。")
            return
        try:
            kws = protocols.parse_keywords(new_keywords)
            if src_mode == src_options[2]:
                use_corpus = resources.builtin_reports_dir(ROOT).relative_to(ROOT).as_posix()
            elif src_mode == "填写本地目录":
                use_corpus = corpus_input.strip()
            else:
                use_corpus = None
            proto_path, project_dir = protocols.create_generic_protocol(
                ROOT, name=new_name, research_question=new_question, keywords=kws, corpus_dir=use_corpus)
            saved = 0
            if uploaded:
                cdir = project_dir / "corpus"
                cdir.mkdir(parents=True, exist_ok=True)
                for f in uploaded:
                    (cdir / f.name).write_bytes(f.getvalue())
                    saved += 1
            protocols.set_active_protocol(ROOT, proto_path)
            st.session_state["_pending_reset_widgets"] = True
            st.session_state["_flash_success"] = f"已创建研究“{new_name}”（保存 {saved} 个上传文件）。请在“语料检查”中开始分析。"
            st.rerun()
        except Exception as e:
            st.error(f"创建失败：{e}")


# ---------------- 项目进度/列表辅助 ----------------
def project_progress(protocol_path):
    try:
        d = protocols.load_yaml_file(protocol_path)
    except Exception:
        return ""
    proc = ROOT / d.get("outputs", {}).get("processed_dir", "")
    out = ROOT / d.get("outputs", {}).get("outputs_dir", "")
    steps = []
    if (proc / "corpus_manifest.csv").exists():
        steps.append("语料已检查")
    if (proc / "doc_metrics.csv").exists():
        steps.append("已完成测量")
    if (proc / "analysis_ready_panel.csv").exists():
        steps.append("已融合外部数据")
    if (out / "association_results.md").exists():
        steps.append("已做差异分析")
    if (out / "research_package.zip").exists():
        steps.append("已导出")
    return "、".join(steps) if steps else "尚未开始"


def projects_table(current_path=None):
    rows = []
    for p in projects:
        try:
            d = protocols.load_yaml_file(p["path"])
        except Exception:
            continue
        t = d.get("topic", {})
        rows.append({
            "研究项目": t.get("name", ""),
            "研究问题": t.get("research_question", ""),
            "关键词数": len(d.get("keywords") or []),
            "创建时间": d.get("created_at", ""),
            "进度": project_progress(p["path"]),
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def display_table(df, columns=None):
    if df is None:
        return None
    out = df.copy()
    if columns is not None:
        out = out[[c for c in columns if c in out.columns]].copy()
    out = out.rename(columns={c: COLUMN_CN.get(c, c) for c in out.columns})
    for col in list(out.columns):
        if col in ("纳入状态", "解析状态", "运行状态"):
            out[col] = out[col].map(lambda x: STATUS_CN.get(str(x), x))
        elif col == "文本类型":
            out[col] = out[col].map(lambda x: SAMPLE_GROUP_CN.get(str(x), x))
        elif col == "是否提及":
            out[col] = out[col].map(lambda x: "是" if str(x) in ("1", "1.0", "True", "true") else "否")
    return out


def var_cn(v):
    return reporting.VAR_LABELS.get(v, COLUMN_CN.get(v, v))


def fmt_num(v):
    if v is None or pd.isna(v):
        return "—"
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:.0f}"
    return f"{v:.2f}"


def render_result_card(content_md, key, title="研究结论"):
    if not content_md:
        return
    with st.container(key=key):
        st.markdown(f"### {title}")
        st.markdown(content_md)


def show_plot(fig, key, height=None):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Microsoft YaHei, PingFang SC, Arial, sans-serif", size=13, color="#1f2937"),
        margin=dict(l=30, r=25, t=58, b=45),
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False, "displaylogo": False})


def year_region_conclusion(panel, year):
    sub = panel[panel["year"] == year].sort_values("topic_per_10k", ascending=False).reset_index(drop=True)
    if not len(sub):
        return "该年份没有可比较的地区数据。"
    top, bottom = sub.iloc[0], sub.iloc[-1]
    lines = [f"- **{year} 年重视程度最高**：{top['region']}（每万字 **{float(top['topic_per_10k']):.4f}**）。"]
    if len(sub) >= 3:
        lines.append(f"- 其次：{sub.iloc[1]['region']}（{float(sub.iloc[1]['topic_per_10k']):.4f}）、"
                     f"{sub.iloc[2]['region']}（{float(sub.iloc[2]['topic_per_10k']):.4f}）。")
    lines.append(f"- **最低**：{bottom['region']}（{float(bottom['topic_per_10k']):.4f}）。")
    if len(sub) >= 2:
        if float(bottom["topic_per_10k"]) > 0:
            lines.append(f"- 最高约为最低的 **{float(top['topic_per_10k']) / float(bottom['topic_per_10k']):.1f}** 倍。")
        else:
            lines.append(f"- 最低地区为 0；共有 **{int((sub['topic_per_10k'] == 0).sum())}** 个地区为 0。")
    lines.append("- 这里只比较同一年内的地区，没有把不同年份的数据合并。")
    return "\n".join(lines)


def overall_conclusion(year_stats):
    if year_stats is None or not len(year_stats):
        return None
    ys = year_stats.sort_values("year")
    first, last = ys.iloc[0], ys.iloc[-1]
    return "\n".join([
        f"- **{int(first['year'])} 年**：{int(first['n_regions'])} 个省份，均值 **{float(first['mean']):.4f}**，"
        f"中位数 {float(first['median']):.4f}，零命中省份 {int(first['zero_count'])} 个。",
        f"- **{int(last['year'])} 年**：{int(last['n_regions'])} 个省份，均值 **{float(last['mean']):.4f}**，"
        f"中位数 {float(last['median']):.4f}，零命中省份 {int(last['zero_count'])} 个。",
        "- 以上按年份分别统计；不同年份之间没有合并计算。",
    ])


def change_conclusion(prov_summary, first_year, latest_year):
    if prov_summary is None or not len(prov_summary):
        return None
    ps = prov_summary.sort_values("变化量", ascending=False).reset_index(drop=True)
    top = ps.head(3)
    bottom = ps.tail(1).iloc[0]
    lines = [
        f"- **变化幅度最大的地区（{first_year} → {latest_year} 年）**：" +
        "、".join(f"{r['地区']}（+{float(r['变化量']):.4f}）" for _, r in top.iterrows()) + "。",
        f"- **变化幅度最小的地区**：{bottom['地区']}（{float(bottom['变化量']):+.4f}）。",
        "- 变化量 = 最新年份密度 − 起始年份密度；仅作事实描述，不代表趋势检验。",
    ]
    return "\n".join(lines)


def model_brief(model_df):
    if model_df is None or not len(model_df):
        return "尚未进行差异因素分析，暂时不能判断哪些外部因素与注意力差异相关。"
    terms = model_df[
        ~model_df["term"].astype(str).str.startswith("C(") & (model_df["term"] != "Intercept")
    ].copy()
    if not len(terms):
        return "分析结果中没有可解释的外部变量。"
    terms["p_value"] = pd.to_numeric(terms["p_value"], errors="coerce")
    sig = terms[terms["p_value"] < 0.05]
    if len(sig):
        items = "、".join(f"{var_cn(r['term'])}（p={float(r['p_value']):.3f}）" for _, r in sig.iterrows())
        return f"在整体面板分析中，{items} 与主题密度的统计关联达到显著（p<0.05）。"
    return "在整体面板分析中，所选外部变量均未呈现统计显著关联（p≥0.05）。"


MECHANISM_NOTES = {
    "gdp_per_capita": "经济发展水平较高的地区通常聚集更多人工智能企业、人才和应用场景，政府更有动力在报告中部署 AI 相关任务",
    "rd_intensity": "研发投入强度较高的地区更强调科技创新和产业升级，人工智能更容易进入科技和产业议程",
    "fiscal_per_capita": "财政能力较强的地区更有条件建设算力设施、支持试点和补贴项目，从而更可能把 AI 写进具体任务",
}


def _p_text(p):
    try:
        return f"{float(p):.3f}"
    except Exception:
        return "—"


def _r_dir(r):
    try:
        r = float(r)
    except Exception:
        return ""
    if r > 0.1:
        return "正相关"
    if r < -0.1:
        return "负相关"
    return "接近零相关"


def _corr_lookup(corr_df, var):
    if corr_df is None or not len(corr_df):
        return None
    row = corr_df[corr_df["variable"] == var]
    return row.iloc[0] if len(row) else None


def _model_lookup(model_df, var):
    if model_df is None or not len(model_df):
        return None
    row = model_df[model_df["term"] == var]
    return row.iloc[0] if len(row) else None


def factor_conclusion(model_df, corr_df=None):
    if (model_df is None or not len(model_df)) and (corr_df is None or not len(corr_df)):
        return ("尚未进行差异因素分析。请先在“外部数据”导入 GDP、财政、研发等数据并完成融合，"
                "再到“差异分析”运行分析。")
    lines = []

    # 1) 相关分析
    lines.append("#### 1. 相关性分析（按年份分别计算，不跨年合并）")
    if corr_df is not None and len(corr_df):
        for _, r in corr_df.iterrows():
            nm = var_cn(r["variable"])
            if pd.isna(r.get("median_r")):
                lines.append(f"- **{nm}**：可用年份不足，未能计算相关。")
                continue
            latest_txt = ""
            if pd.notna(r.get("latest_year")) and pd.notna(r.get("latest_r")):
                latest_txt = (f"；{int(r['latest_year'])} 年 r={float(r['latest_r']):.2f}"
                              f"（p={_p_text(r.get('latest_p'))}）")
            lines.append(f"- **{nm}**：各年相关系数中位数 r={float(r['median_r']):.2f}"
                         f"（范围 {float(r['min_r']):.2f} 至 {float(r['max_r']):.2f}，{_r_dir(r['median_r'])}）"
                         f"{latest_txt}。")
    else:
        lines.append("- 暂无相关分析结果。")

    # 2) 回归分析
    lines.append("")
    lines.append("#### 2. 回归分析（控制地区固有差异与年份共同变化）")
    if model_df is not None and len(model_df):
        terms = model_df[
            ~model_df["term"].astype(str).str.startswith("C(") & (model_df["term"] != "Intercept")
        ].copy()
        has_region = any(str(t).startswith("C(region)") for t in model_df["term"])
        has_year = any(str(t).startswith("C(year)") for t in model_df["term"])
        if has_region and has_year:
            lines.append("- **模型设定**：同时控制地区固定效应和年份固定效应，用来区分“省份本来不同”“各年整体变化”和“变量关联”。")
        elif has_region or has_year:
            lines.append("- **模型设定**：控制了部分地区或年份差异，未同时控制两项，解读需谨慎。")
        else:
            lines.append("- **模型设定**：未控制地区或年份差异（可能因变量共线），结果需谨慎看待。")
        if len(terms):
            terms["p_value"] = pd.to_numeric(terms["p_value"], errors="coerce")
            terms["coef"] = pd.to_numeric(terms["coef"], errors="coerce")
            for _, r in terms.iterrows():
                sig_flag = "统计显著" if (pd.notna(r["p_value"]) and float(r["p_value"]) < 0.05) else "不显著"
                coef = float(r["coef"]) if pd.notna(r["coef"]) else 0.0
                sign = "+" if coef >= 0 else ""
                lines.append(f"- **{var_cn(r['term'])}**：系数 {sign}{coef:.3f}，p={_p_text(r['p_value'])}，{sig_flag}。")
            sig = terms[terms["p_value"] < 0.05]
            lines.append("")
            if len(sig):
                lines.append("- **综合解读**：在控制地区固有差异和年份共同变化后，" +
                             "、".join(var_cn(x) for x in sig["term"]) +
                             " 与每万字密度的统计关联达到显著，可以作为解释省际差异的重点线索；"
                             "但显著只代表统计上不容易由偶然波动造成，仍需因果设计和过程证据来确认原因。")
            else:
                lines.append("- **综合解读**：在控制地区固有差异和年份共同变化后，所选外部变量与每万字密度均未呈现统计显著关联。"
                             "这说明这些变量对“同一年内省份差异”和“同一省份年度变化”的独立解释比较有限；"
                             "省际差异更可能来自未纳入的因素（如政策试点、产业规划、领导偏好、上级部署等），或者受文本测量口径影响。"
                             "因此，当前只能把它们当作“相关线索”，不能直接说它们导致了差异。")
    else:
        lines.append("- 尚未估计回归模型。")

    # 3) 可能机制
    lines.append("")
    lines.append("#### 3. 可能的作用路径（待检验）")
    mech = []
    if model_df is not None and len(model_df):
        terms = model_df[
            ~model_df["term"].astype(str).str.startswith("C(") & (model_df["term"] != "Intercept")
        ]
        for v in terms["term"].astype(str):
            if v in MECHANISM_NOTES:
                mech.append(f"- **{var_cn(v)}**：{MECHANISM_NOTES[v]}。")
    if mech:
        lines += mech
        lines.append("- **说明**：这些路径是否成立，需要结合两省对比、政策文件和案例材料进一步验证。")
    else:
        lines.append("- 暂无可对应的机制说明。")

    # 4) 因果边界
    lines.append("")
    lines.append("#### 4. 因果分析说明")
    lines.append("- 相关分析和回归分析只能说明“是否同向变化、控制地区/年份差异后是否仍有关联”，属于统计关联，不能直接证明因果。")
    lines.append("- 上述相关方向与回归结果可以作为“可能原因”的线索；要证明因果，还需要研究设计支持，例如政策试点前后对比（DID）、工具变量、断点回归或政策过程追踪。")
    lines.append("- 当前工具不自动给出因果结论；还需要考虑未纳入的因素（如试点身份、产业规划、领导偏好、上级部署等）。")
    return "\n".join(lines)


def _top_keywords(evidence, province):
    if evidence is None or not len(evidence) or "region" not in evidence.columns:
        return None, []
    ev = evidence[evidence["region"].fillna("").astype(str) == province].copy()
    if not len(ev):
        return None, []
    ev["year_num"] = pd.to_numeric(ev["year"], errors="coerce")
    ev = ev.dropna(subset=["year_num"])
    if not len(ev):
        return None, []
    yr = int(ev["year_num"].max())
    ev = ev[ev["year_num"] == yr]
    g = ev.groupby("keyword", as_index=False)["hit_count"].sum().sort_values("hit_count", ascending=False)
    return yr, [(str(r["keyword"]), int(r["hit_count"])) for _, r in g.head(3).iterrows()]


def pair_conclusion(pair, rdata, model_df, main_vars, corr_df=None, evidence=None):
    a, b = pair["province_a"], pair["province_b"]
    la, lb = pair.get("a"), pair.get("b")
    if not la or not lb:
        return "所选省份数据不足。"
    latest = pair["latest_year"]
    higher = pair.get("higher", "")
    gap_start = abs(la["first_value"] - lb["first_value"])
    gap_end = pair.get("gap", 0.0)
    if gap_end > gap_start + 0.05:
        gap_trend = "有所扩大"
    elif gap_end < gap_start - 0.05:
        gap_trend = "有所缩小"
    else:
        gap_trend = "总体接近"
    ratio_txt = f"，最高约为最低的 {pair['ratio']} 倍" if pair.get("ratio") else ""
    fm_a, fm_b = la.get("first_mention"), lb.get("first_mention")
    if fm_a and fm_b:
        if fm_a < fm_b:
            fm_txt = f"{a} 在 {fm_a} 年首次提及，比 {b}（{fm_b} 年）早 {fm_b - fm_a} 年，议程起步更早"
        elif fm_b < fm_a:
            fm_txt = f"{b} 在 {fm_b} 年首次提及，比 {a}（{fm_a} 年）早 {fm_a - fm_b} 年，议程起步更早"
        else:
            fm_txt = f"两省同在 {fm_a} 年首次提及关键词"
    elif fm_a:
        fm_txt = f"仅 {a} 在 {fm_a} 年及以后出现关键词命中"
    elif fm_b:
        fm_txt = f"仅 {b} 在 {fm_b} 年及以后出现关键词命中"
    else:
        fm_txt = "两省文本均未命中关键词"

    lines = [
        "#### 1. 差异表现与形成过程",
        f"- **最新年份（{latest} 年）**：{a} 每万字密度 **{la['latest']:.4f}**，{b} **{lb['latest']:.4f}**；"
        f"差距 **{gap_end:.4f}**{ratio_txt}，{higher} 的重视程度更高。",
        f"- **差距变化**：两省差距从起始年的 {gap_start:.4f} 变为最新年的 {gap_end:.4f}，{gap_trend}。",
        f"- **首次提及**：{fm_txt}。",
        f"- **各自最高年份**：{a} 在 {la['peak_year']} 年最高（{la['peak_value']:.4f}），"
        f"{b} 在 {lb['peak_year']} 年最高（{lb['peak_value']:.4f}）。",
        f"- **期间均值（{rdata['first_year']}—{rdata['latest_year']}）**：{a} {la['mean']:.4f}，{b} {lb['mean']:.4f}。",
    ]

    # 2) 外部条件差异
    lines += ["", f"#### 2. 外部条件差异（{latest} 年）"]
    panel = rdata["panel"]
    latest_rows = panel[panel["year"] == latest]
    factor_sentences, agreements, comparisons = [], 0, 0
    for v in main_vars:
        ra = latest_rows[latest_rows["region"] == a]
        rb = latest_rows[latest_rows["region"] == b]
        if not len(ra) or not len(rb):
            continue
        xa = pd.to_numeric(ra.iloc[0][v], errors="coerce")
        xb = pd.to_numeric(rb.iloc[0][v], errors="coerce")
        cm = pd.to_numeric(latest_rows[v], errors="coerce").mean()
        if pd.isna(xa) or pd.isna(xb):
            continue
        comparisons += 1
        if float(xa) > float(xb):
            diff_txt = f"{a} 高于 {b}（{fmt_num(xa)} vs {fmt_num(xb)}）"
            if higher == a:
                agreements += 1
        elif float(xb) > float(xa):
            diff_txt = f"{b} 高于 {a}（{fmt_num(xb)} vs {fmt_num(xa)}）"
            if higher == b:
                agreements += 1
        else:
            diff_txt = f"两省相同（{fmt_num(xa)}）"
        factor_sentences.append(f"- **{var_cn(v)}**：{diff_txt}，全国均值 {fmt_num(cm)}。")
    if factor_sentences:
        lines += factor_sentences
        lines.append(f"- **小结**：在 {comparisons} 个可比外部条件中，高注意力的一方（{higher}）有 {agreements} 个条件数值更高。")
    else:
        lines.append("- 当前没有可用的外部统计变量，无法从 GDP、财政、研发等条件比较两省。")

    # 3) 相关与回归
    lines += ["", "#### 3. 相关与回归证据"]
    stats_sentences = []
    for v in main_vars:
        c = _corr_lookup(corr_df, v)
        m = _model_lookup(model_df, v)
        seg = []
        if c is not None and pd.notna(c.get("median_r")):
            seg.append(f"各年相关系数中位数 r={float(c['median_r']):.2f}（{_r_dir(c['median_r'])}）")
        if m is not None:
            coef = pd.to_numeric(m.get("coef"), errors="coerce")
            pv = pd.to_numeric(m.get("p_value"), errors="coerce")
            if pd.notna(coef) and pd.notna(pv):
                flag = "统计显著" if pv < 0.05 else "不显著"
                sign = "+" if coef >= 0 else ""
                seg.append(f"控制地区和年份差异后回归系数 {sign}{float(coef):.3f}（p={float(pv):.3f}，{flag}）")
            elif pd.notna(coef):
                seg.append(f"回归系数 {float(coef):.3f}")
        if seg:
            stats_sentences.append(f"- **{var_cn(v)}**：" + "，".join(seg) + "。")
    if stats_sentences:
        lines += stats_sentences
        lines.append("- **解读**：若某因素与密度正相关，且高注意力省份在该因素上也更高，它可作为方向一致的候选解释；"
                     "若回归不显著，说明在控制地区和年份差异后，这条解释仍不确定。")
    else:
        lines.append("- 尚未进行相关或回归分析，暂无统计证据。")

    # 4) 可能机制
    lines += ["", "#### 4. 可能的作用机制（待检验）"]
    mech = [f"- **{var_cn(v)}**：{MECHANISM_NOTES[v]}。" for v in main_vars if v in MECHANISM_NOTES]
    if mech:
        lines += mech
        lines.append("- **说明**：资源条件可能通过“产业基础与人才 → 政策议程重视 → 具体项目与试点 → 文本中对 AI 的表述增加”这一链条影响注意力；"
                     "现有数据只能观察到部分环节，不能把整条链条当作已证实的因果机制。")
    else:
        lines.append("- 暂无可对应的机制说明。")

    # 5) 文本表述差异
    lines += ["", "#### 5. 文本表述差异"]
    if evidence is not None and len(evidence):
        yr_a, kw_a = _top_keywords(evidence, a)
        yr_b, kw_b = _top_keywords(evidence, b)
        txt_a = "、".join(f"{k}（{n} 次）" for k, n in kw_a) if kw_a else "无关键词命中"
        txt_b = "、".join(f"{k}（{n} 次）" for k, n in kw_b) if kw_b else "无关键词命中"
        lines.append(f"- **{a}**：最近命中关键词的年份为 {yr_a if yr_a else '—'} 年，主要关键词：{txt_a}。")
        lines.append(f"- **{b}**：最近命中关键词的年份为 {yr_b if yr_b else '—'} 年，主要关键词：{txt_b}。")
        lines.append("- **提示**：从用词可以初步判断两省是把 AI 放在科技产业、算力基础设施还是应用场景上，具体语境见下方原文引用。")
    else:
        lines.append("- 暂无原文证据。")

    # 6) 综合判断
    lines += [
        "", "#### 6. 综合判断与边界",
        "- **综合来看**：两省注意力差异可以从“进入议程的早晚、后续表述强度的变化、经济财政与研发条件”三方面描述；"
        "资源条件与文本表述的方向一致性可以作为“可能原因”的线索。",
        "- **分析边界**：现有数据属于观察数据，相关与回归只能说明统计关联，不能证明因果。"
        "要确认原因，还需补充省级 AI 政策文件、试点名单、财政科技支出、算力项目等材料，或利用政策试点设计准自然实验（如 DID）或开展过程追踪。",
    ]
    return "\n".join(lines)


def build_trend_frame(panel, regions, var="topic_per_10k"):
    rows = []
    for reg in regions:
        g = panel[panel["region"] == reg].sort_values("year")
        for _, r in g.iterrows():
            rows.append({"年份": int(r["year"]), "系列": reg, "数值": pd.to_numeric(r[var], errors="coerce")})
    avg = panel.groupby("year")[var].mean().reset_index()
    for _, r in avg.iterrows():
        rows.append({"年份": int(r["year"]), "系列": "全部省份均值", "数值": float(r[var])})
    return pd.DataFrame(rows)


def province_quotes(evidence, province, max_items=2):
    if evidence is None or not len(evidence) or "region" not in evidence.columns:
        return None, []
    ev = evidence[evidence["region"].fillna("").astype(str) == province].copy()
    if not len(ev):
        return None, []
    ev["year_num"] = pd.to_numeric(ev["year"], errors="coerce")
    ev = ev.dropna(subset=["year_num"])
    if not len(ev):
        return None, []
    yr = int(ev["year_num"].max())
    ev = ev[ev["year_num"] == yr].sort_values("hit_count", ascending=False)
    items = []
    for _, r in ev.head(max_items).iterrows():
        sents = [s.strip()[:180] for s in str(r.get("evidence_sentences", "")).split(" || ") if s.strip()]
        items.append((str(r["keyword"]), int(r["hit_count"]), sents[:2]))
    return yr, items


def render_workspace():
    import plotly.express as px
    st.title(topic.get("name", "研究项目"))
    if topic.get("research_question"):
        st.caption(f"研究问题：{topic['research_question']}")
    project_key = Path(active_path).stem

    manifest = read_csv(PROCESSED / "corpus_manifest.csv")
    doc_metrics = read_csv(PROCESSED / "doc_metrics.csv")
    evidence = read_csv(PROCESSED / "topic_evidence.csv")
    ready = read_csv(PROCESSED / "analysis_ready_panel.csv")
    run_log = agent.read_run_log()

    page_options = ["研究结果", "语料检查", "文本测量", "外部数据", "差异分析", "原文证据", "设置与导出"]
    wpage = st.pills("项目页面", page_options, default="研究结果", selection_mode="single",
                     key=f"workspace_page_{project_key}")
    if isinstance(wpage, list):
        wpage = wpage[0] if wpage else "研究结果"
    wpage = wpage or "研究结果"

    # ================= 研究结果 =================
    if wpage == "研究结果":
        rdata = reporting.prepare_report_data(protocol, ROOT)
        if not rdata["ready"]:
            st.info("还没有可展示的结果。请按顺序完成：语料检查 → 文本测量 → 外部数据（可选） → 差异分析（可选）。")
            st.markdown(
                "**这个页面将生成什么？**\n"
                "- 整体趋势：各年度均值、中位数与分布变化；\n"
                "- 地区差异：各省在同一年的排序、四大区域对比、省份×年份热力图；\n"
                "- 年份变化：各省首尾年份变化幅度；\n"
                "- 差异因素：结合 GDP、财政、研发等外部数据，分析相关性、回归关联和因果解释边界；\n"
                "- 两省对比：任选两个省份，比较重视程度、时间变化、外部条件，并给出原文依据。"
            )
        else:
            panel = rdata["panel"]
            year_stats = rdata["year_stats"]
            prov_summary = rdata["province_summary"]
            block_stats = rdata["block_stats"]
            latest_year = rdata["latest_year"]
            first_year = rdata["first_year"]
            model_tbl = read_csv(OUTPUTS / "association_model.csv")
            corr = read_csv(OUTPUTS / "association_correlations.csv")
            ext_vars = rdata["ext_vars"]
            preferred = [v for v in ["gdp_per_capita", "rd_intensity", "fiscal_per_capita"] if v in ext_vars]
            main_vars = preferred if preferred else ext_vars[:4]

            st.caption(f"数据范围：{panel['region'].nunique()} 个地区，{first_year}—{latest_year} 年。以下各节按年份分开比较。")
            sections = ["一、整体趋势", "二、地区差异", "三、年份变化", "四、差异因素", "五、两省对比"]
            sec = st.segmented_control("报告分区", sections, default=sections[0],
                                       key=f"result_section_{project_key}")
            if isinstance(sec, list):
                sec = sec[0] if sec else sections[0]
            sec = sec or sections[0]

            # ---------- 一、整体趋势 ----------
            if sec == sections[0]:
                st.subheader("一、整体趋势（时间变化）")
                st.caption("看各年整体变化，以及每年省份之间的差距。")
                render_result_card(overall_conclusion(year_stats), "result_card_overall", "本节结论")
                view1 = st.segmented_control("图表视图", ["年度趋势线", "年度分布箱线图"],
                                             default="年度趋势线", key=f"trend_view_{project_key}")
                if view1 == "年度分布箱线图":
                    fig_box = px.box(panel, x="year", y="topic_per_10k", points="outliers",
                                     labels={"year": "年份", "topic_per_10k": "每万字密度"},
                                     title="各年度省份分布（箱线图）")
                    show_plot(fig_box, f"plot_box_{project_key}", height=400)
                else:
                    fig = px.line(year_stats, x="year", y=["mean", "median"], markers=True,
                                  labels={"year": "年份", "value": "每万字密度", "variable": "指标"},
                                  title="各年度均值与中位数")
                    fig.update_layout(legend_title_text="")
                    show_plot(fig, f"plot_trend_{project_key}", height=400)
                with st.expander("查看年度统计表"):
                    ys_show = year_stats.rename(columns={
                        "year": "年份", "n_regions": "省份数", "mean": "均值", "median": "中位数",
                        "q25": "下四分位数", "q75": "上四分位数", "min": "最小值", "max": "最大值",
                        "zero_count": "零命中省份数"})
                    st.dataframe(ys_show, width="stretch", hide_index=True)

            # ---------- 二、地区差异 ----------
            elif sec == sections[1]:
                st.subheader("二、地区差异（同一年内比较）")
                st.caption("选一个年份，比较同年各省和东部/中部/西部/东北的差别。")
                years = sorted(panel["year"].unique().tolist(), reverse=True)
                y_sel = st.selectbox("选择年份", years, key=f"res_year_{project_key}")
                render_result_card(year_region_conclusion(panel, y_sel), "result_card_region", "本节结论")
                sub = panel[panel["year"] == y_sel].sort_values("topic_per_10k", ascending=True)
                view2 = st.segmented_control("图表视图", ["省份排序", "四大区域趋势", "省×年热力图"],
                                             default="省份排序", key=f"region_view_{project_key}")
                if view2 == "四大区域趋势":
                    if block_stats is not None and len(block_stats):
                        bs = block_stats[block_stats["区域板块"].isin(["东部", "中部", "西部", "东北"])]
                        if len(bs):
                            fig_block = px.line(bs, x="year", y="mean", color="区域板块", markers=True,
                                                labels={"year": "年份", "mean": "每万字密度（区域均值）", "区域板块": "区域"},
                                                title="四大区域年度均值变化（东部/中部/西部/东北）")
                            show_plot(fig_block, f"plot_block_{project_key}", height=400)
                    else:
                        st.info("没有可用的区域分组数据。")
                elif view2 == "省×年热力图":
                    heat = panel.pivot_table(index="region", columns="year", values="topic_per_10k", aggfunc="first")
                    heat = heat.reindex(panel.groupby("region")["topic_per_10k"].mean().sort_values(ascending=False).index)
                    fig_heat = px.imshow(heat, aspect="auto",
                                         labels={"x": "年份", "y": "地区", "color": "每万字密度"},
                                         title="各省份逐年变化热力图", color_continuous_scale="YlOrRd")
                    show_plot(fig_heat, f"plot_heat_{project_key}", height=600)
                else:
                    fig_rank = px.bar(sub, x="topic_per_10k", y="region", orientation="h",
                                      labels={"topic_per_10k": "每万字密度", "region": "地区"},
                                      title=f"{y_sel} 年各地区排序（仅同年内比较）")
                    show_plot(fig_rank, f"plot_rank_{project_key}_{y_sel}",
                              height=min(640, max(420, 20 * len(sub) + 100)))
                with st.expander(f"查看 {y_sel} 年全部地区数据"):
                    show = sub.sort_values("topic_per_10k", ascending=False).reset_index(drop=True)
                    show.insert(0, "排名", range(1, len(show) + 1))
                    show["区域板块"] = show["region"].map(reporting.region_block)
                    st.dataframe(show[["排名", "region", "区域板块", "topic_per_10k", "n_docs"]].rename(
                        columns={"region": "地区", "topic_per_10k": "每万字密度", "n_docs": "文档数"}),
                        width="stretch", hide_index=True)

            # ---------- 三、年份变化 ----------
            elif sec == sections[2]:
                st.subheader("三、年份变化（各省首尾对比）")
                st.caption("看各省从起始年到最新年的变化幅度。")
                render_result_card(change_conclusion(prov_summary, first_year, latest_year), "result_card_change", "本节结论")
                if prov_summary is not None and len(prov_summary):
                    ps_sorted = prov_summary.sort_values("变化量", ascending=True)
                    fig_change = px.bar(ps_sorted, x="变化量", y="地区", orientation="h",
                                        labels={"变化量": "变化量（最新年 − 起始年，每万字）", "地区": "地区"},
                                        title=f"各省首尾年份变化（{first_year} → {latest_year} 年）")
                    show_plot(fig_change, f"plot_change_{project_key}",
                              height=min(640, max(420, 20 * len(ps_sorted) + 100)))
                    with st.expander("查看分省汇总表（起始年、最新年、最高年、首次提及年）"):
                        st.dataframe(prov_summary, width="stretch", hide_index=True)

            # ---------- 四、差异因素 ----------
            elif sec == sections[3]:
                st.subheader("四、差异因素分析（相关、回归与因果边界）")
                st.caption("相关按年分别计算；回归控制地区和年份差异；结论框可上下滚动。")
                if not ext_vars:
                    st.info("尚未导入外部数据。请到“外部数据”上传 GDP、财政、研发等表格并完成融合。")
                else:
                    render_result_card(factor_conclusion(model_tbl, corr), "result_card_factors", "本节结论")
                    view4 = st.segmented_control("图表视图", ["相关程度", "变量散点图"],
                                                 default="相关程度", key=f"factor_view_{project_key}")
                    if view4 == "变量散点图":
                        years = sorted(panel["year"].unique().tolist(), reverse=True)
                        fc1, fc2 = st.columns(2)
                        f_var = fc1.selectbox("外部因素", main_vars, format_func=var_cn,
                                              key=f"res_factor_{project_key}")
                        f_year = fc2.selectbox("年份", years, key=f"res_factor_year_{project_key}")
                        fy = panel[(panel["year"] == f_year) & panel[f_var].notna()].copy()
                        if len(fy):
                            fig_sc = px.scatter(fy, x=f_var, y="topic_per_10k", hover_name="region", trendline="ols",
                                                labels={f_var: var_cn(f_var), "topic_per_10k": "每万字密度"},
                                                title=f"{f_year} 年：{var_cn(f_var)} 与重视程度（同年内散点）")
                            show_plot(fig_sc, f"plot_factor_scatter_{project_key}", height=440)
                    else:
                        if corr is not None and len(corr):
                            c_plot = corr.dropna(subset=["median_r"]).copy()
                            if len(c_plot):
                                c_plot["因素"] = c_plot["variable"].map(var_cn)
                                fig_corr = px.bar(c_plot.sort_values("median_r"), x="median_r", y="因素",
                                                  orientation="h",
                                                  labels={"median_r": "各年相关系数中位数 r", "因素": "外部因素"},
                                                  title="各外部因素与密度的相关程度（分年度计算后取中位数）")
                                fig_corr.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
                                show_plot(fig_corr, f"plot_corr_bar_{project_key}",
                                          height=min(460, max(300, 28 * len(c_plot) + 100)))
                    if corr is not None and len(corr):
                        with st.expander("查看分年度相关表（每年单独计算，不跨年合并）"):
                            c_show = corr.copy()
                            c_show["variable"] = c_show["variable"].map(var_cn)
                            st.dataframe(c_show.rename(columns={
                                "variable": "变量", "n_years": "年份数", "median_r": "中位相关系数",
                                "min_r": "最小相关系数", "max_r": "最大相关系数", "latest_year": "最新年份",
                                "latest_r": "最新年份相关系数", "latest_p": "最新年份显著性"}),
                                width="stretch", hide_index=True)
                    if model_tbl is not None and len(model_tbl):
                        with st.expander("查看回归结果（控制地区和年份差异后）"):
                            m_show = model_tbl[
                                ~model_tbl["term"].astype(str).str.startswith("C(") & (model_tbl["term"] != "Intercept")
                            ].copy()
                            m_show["term"] = m_show["term"].map(var_cn)
                            st.dataframe(m_show.rename(columns=COLUMN_CN), width="stretch", hide_index=True)

            # ---------- 五、两省对比 ----------
            else:
                st.subheader("五、两省对比与原因分析")
                st.caption("选两个省份，对比趋势、外部条件与原文依据；结论框可上下滚动。")
                regions = sorted(panel["region"].dropna().unique().tolist())
                lr = rdata["latest_rank"]
                top_default = lr.iloc[0]["region"] if len(lr) else regions[0]
                bottom_default = lr.iloc[-1]["region"] if len(lr) else regions[-1]
                pc1, pc2, pc3 = st.columns(3)
                a = pc1.selectbox("省份 A", regions, index=regions.index(top_default),
                                  key=f"pair_a_{project_key}")
                b = pc2.selectbox("省份 B", regions, index=regions.index(bottom_default),
                                  key=f"pair_b_{project_key}")
                pair_factor = main_vars[0] if main_vars else None
                if main_vars:
                    pair_factor = pc3.selectbox("外部因素", main_vars, format_func=var_cn,
                                                key=f"pair_factor_{project_key}")
                if a == b:
                    st.warning("请选择两个不同的省份。")
                else:
                    pair = reporting.pair_summary(rdata, a, b, pair_factor)
                    render_result_card(pair_conclusion(pair, rdata, model_tbl, main_vars, corr_df=corr, evidence=evidence),
                                       "result_card_pair", "本节结论")
                    views = ["两省趋势", "全国散点位置"] + (["外部因素趋势"] if main_vars else [])
                    view5 = st.segmented_control("图表视图", views, default="两省趋势",
                                                 key=f"pair_view_{project_key}")
                    if view5 == "全国散点位置" and main_vars:
                        ly2 = panel[panel["year"] == latest_year][["region", "topic_per_10k", pair_factor]].copy()
                        ly2["分组"] = ly2["region"].map(lambda r: a if r == a else (b if r == b else "其他省份"))
                        fig_ps = px.scatter(ly2, x=pair_factor, y="topic_per_10k", color="分组", hover_name="region",
                                            color_discrete_map={"其他省份": "#cbd5e1", a: "#ef4444", b: "#2563eb"},
                                            labels={pair_factor: var_cn(pair_factor), "topic_per_10k": "每万字密度", "分组": ""},
                                            title=f"{latest_year} 年全部省份分布：标出 {a} 与 {b}")
                        show_plot(fig_ps, f"plot_pair_scatter_{project_key}", height=440)
                    elif view5 == "外部因素趋势" and main_vars:
                        ft = build_trend_frame(panel, [a, b], var=pair_factor)
                        fig_ft = px.line(ft, x="年份", y="数值", color="系列", markers=True,
                                         labels={"数值": var_cn(pair_factor), "系列": "地区"},
                                         title=f"{a} 与 {b} 的{var_cn(pair_factor)}变化")
                        show_plot(fig_ft, f"plot_pair_factor_{project_key}", height=400)
                    else:
                        trend_df = build_trend_frame(panel, [a, b])
                        fig_pt = px.line(trend_df, x="年份", y="数值", color="系列", markers=True,
                                         labels={"数值": "每万字密度", "系列": "地区"},
                                         title=f"{a} 与 {b} 的年度变化（同图给出全部省份均值）")
                        show_plot(fig_pt, f"plot_pair_trend_{project_key}", height=400)
                    if main_vars:
                        with st.expander(f"查看 {latest_year} 年两省外部条件对比表"):
                            ly = panel[panel["year"] == latest_year]
                            rows = []
                            for v in main_vars:
                                vals = {}
                                for col, reg in [("a", a), ("b", b)]:
                                    r = ly[ly["region"] == reg]
                                    vals[col] = float(pd.to_numeric(r.iloc[0][v], errors="coerce")) if len(r) else None
                                mean_v = float(pd.to_numeric(ly[v], errors="coerce").mean()) if v in ly.columns else None
                                rows.append({"指标": var_cn(v), a: fmt_num(vals["a"]), b: fmt_num(vals["b"]),
                                             "全国均值": fmt_num(mean_v)})
                            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                    with st.expander("查看两省原文依据（最近一次命中关键词的句子）"):
                        qc1, qc2 = st.columns(2)
                        for col, prov in [(qc1, a), (qc2, b)]:
                            with col:
                                yr_q, items = province_quotes(evidence, prov)
                                if not items:
                                    st.info(f"{prov}：文本中没有命中关键词。")
                                else:
                                    st.markdown(f"**{prov}（{yr_q} 年）**")
                                    for kw, cnt, sents in items:
                                        st.markdown(f"- 关键词“{kw}”（命中 {cnt} 次）")
                                        for s in sents:
                                            st.markdown(f"  > {s}")

    # ================= 语料检查 =================
    if wpage == "语料检查":
        st.subheader("语料检查")
        st.caption("检查文本识别、重复、缺失和异常。")
        if st.button("运行语料检查", type="primary", key="btn_ingest"):
            with st.spinner("正在检查语料…"):
                res = agent.run_step("ingest_and_validate_corpus")
            show_step_result(res)
            manifest = read_csv(PROCESSED / "corpus_manifest.csv")
        if manifest is not None and len(manifest):
            n_files = int((manifest["file_name"].fillna("").astype(str).str.strip() != "").sum())
            n_included = int(manifest["include_status"].isin(["included", "excluded_central"]).sum())
            n_central = int((manifest["include_status"] == "excluded_central").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("扫描文件", n_files)
            c2.metric("纳入分析", n_included)
            c3.metric("中央/上级单列", n_central)
            st.subheader("语料清单")
            st.dataframe(display_table(manifest, ["doc_id", "region", "year", "file_name",
                                                  "effective_char_count", "include_status", "issue_message"]),
                         width="stretch", height=340, hide_index=True)
            manual = read_csv(OUTPUTS / "manual_review.csv")
            if manual is not None and len(manual):
                st.warning(f"有 {len(manual)} 条记录需要处理。")
                st.dataframe(display_table(manual, ["doc_id", "region", "year", "file_name",
                                                     "include_status", "issue_type", "issue_message"]),
                             width="stretch", hide_index=True)
        else:
            st.info("尚未生成语料清单，请点击上方按钮。")
        report = read_text(OUTPUTS / "data_quality_report.md")
        if report:
            with st.expander("查看完整质量报告"):
                st.markdown(report)

    # ================= 文本测量 =================
    if wpage == "文本测量":
        st.subheader("文本测量")
        st.caption("按关键词计算每万字密度、是否提及和议题句占比。")
        if st.button("运行文本测量", type="primary", key="btn_metrics"):
            with st.spinner("正在计算…"):
                res = agent.run_step("build_attention_dataset")
            show_step_result(res)
            doc_metrics = read_csv(PROCESSED / "doc_metrics.csv")
            evidence = read_csv(PROCESSED / "topic_evidence.csv")
        if doc_metrics is not None and len(doc_metrics):
            st.subheader("每篇文本的测量结果")
            st.dataframe(display_table(doc_metrics, ["doc_id", "region", "year", "sample_group",
                                                      "keyword_hits", "effective_char_count",
                                                      "topic_per_10k", "mentioned", "topic_sentence_share"]),
                         width="stretch", height=340, hide_index=True)
            st.code("每万字密度 = 关键词命中次数 ÷ 有效字数 × 10000")
            st.caption("有效字数只统计汉字、字母和数字；关键词按最长匹配、不重复计数。")
            st.download_button("下载文本测量数据（CSV）", doc_metrics.to_csv(index=False).encode("utf-8-sig"),
                               file_name="doc_metrics.csv")
            ry_show = read_csv(PROCESSED / "region_year_metrics.csv")
            if ry_show is not None and len(ry_show):
                with st.expander(f"地区—年份数据（{len(ry_show)} 行）"):
                    st.dataframe(display_table(ry_show), width="stretch", hide_index=True)
            if evidence is not None and len(evidence):
                with st.expander(f"关键词原文证据（{len(evidence)} 行，此处显示前 200 行）"):
                    st.dataframe(display_table(evidence.head(200), ["doc_id", "region", "year", "keyword",
                                                                     "hit_count", "file_name", "evidence_sentences"]),
                                 width="stretch", hide_index=True)
        else:
            st.info("尚未生成测量结果，请先完成语料检查。")

    # ================= 外部数据 =================
    if wpage == "外部数据":
        st.subheader("外部数据")
        ext_dir = ROOT / protocol["external_data"]["dir"]
        st.caption("导入 GDP、财政、研发等地区—年份数据并融合。")
        ext_files = sorted([p.name for p in ext_dir.glob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls")]) if ext_dir.is_dir() else []
        st.write("已导入文件：", ext_files if ext_files else "无")
        up = st.file_uploader("上传表格文件（CSV 或 XLSX）", type=["csv", "xlsx"], accept_multiple_files=True,
                              key="ext_uploader")
        st.caption("表格需包含省份/地区列（province 或 region）与年份列（year）。")
        ec1, ec2, ec3 = st.columns(3)
        if ec1.button("保存上传文件", key="btn_save_ext"):
            if not up:
                st.warning("请先选择文件。")
            else:
                ext_dir.mkdir(parents=True, exist_ok=True)
                for f in up:
                    (ext_dir / f.name).write_bytes(f.getvalue())
                st.success(f"已保存 {len(up)} 个文件。")
                st.rerun()
        if ec2.button("使用内置省域统计数据", key="btn_builtin_stats"):
            try:
                resources.copy_stats_to_project(ROOT, protocol)
                st.success("已复制到项目外部数据目录。")
                st.rerun()
            except Exception as e:
                st.error(f"复制失败：{e}")
        if ec3.button("开始融合", type="primary", key="btn_merge_ext"):
            with st.spinner("正在融合…"):
                res = agent.run_step("merge_external_panel")
            show_step_result(res)
            ready = read_csv(PROCESSED / "analysis_ready_panel.csv")
        if ready is not None and len(ready):
            st.subheader("融合结果预览")
            show_cols = [c for c in ready.columns if c not in ("protocol_version", "doc_sha256")]
            st.dataframe(display_table(ready.head(200), show_cols), width="stretch", hide_index=True)
            st.download_button("下载融合后的数据（CSV）", ready.to_csv(index=False).encode("utf-8-sig"),
                               file_name="analysis_ready_panel.csv")
        ext_report = read_text(OUTPUTS / "external_merge_report.md")
        if ext_report:
            with st.expander("查看外部数据融合报告"):
                st.markdown(ext_report)

    # ================= 差异分析 =================
    if wpage == "差异分析":
        st.subheader("差异分析")
        st.caption("分析外部变量与密度是否相关；相关按年分别计算，回归控制地区和年份差异；结果只作统计关联。")
        if ready is None or not len(ready):
            st.info("请先在“③ 外部数据”导入数据并开始融合。")
        else:
            candidates = [c for c in ready.columns
                          if c not in generic_flow.METRIC_EXCLUDE
                          and pd.api.types.is_numeric_dtype(ready[c])
                          and ready[c].notna().sum() >= 3 and ready[c].nunique(dropna=True) >= 2]
            saved_file = PROCESSED / "association_predictors.json"
            default_sel = []
            if saved_file.exists():
                try:
                    default_sel = [c for c in json.loads(saved_file.read_text(encoding="utf-8")) if c in candidates]
                except Exception:
                    default_sel = []
            if not default_sel:
                default_sel = generic_flow._auto_select_predictors(ready, candidates)
            selected = st.multiselect("选择要分析的外部变量（默认已剔除高度共线列）", candidates,
                                      default=default_sel, format_func=var_cn,
                                      key=f"assoc_predictors_{project_key}")
            if st.button("开始分析", type="primary", key="btn_assoc"):
                saved_file.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
                with st.spinner("正在计算…"):
                    res = agent.run_step("run_preregistered_models")
                show_step_result(res)
            model_tbl = read_csv(OUTPUTS / "association_model.csv")
            corr = read_csv(OUTPUTS / "association_correlations.csv")
            render_result_card(factor_conclusion(model_tbl, corr), "result_card_factors_detail", "本节结论")
            corr = read_csv(OUTPUTS / "association_correlations.csv")
            if corr is not None and len(corr):
                st.markdown("**分年度相关（每年单独计算，不跨年合并）**")
                c_show = corr.copy()
                c_show["variable"] = c_show["variable"].map(var_cn)
                st.dataframe(c_show.rename(columns={
                    "variable": "变量", "n_years": "年份数", "median_r": "中位相关系数",
                    "min_r": "最小相关系数", "max_r": "最大相关系数", "latest_year": "最新年份",
                    "latest_r": "最新年份相关系数", "latest_p": "最新年份显著性"}),
                    width="stretch", hide_index=True)
            if model_tbl is not None and len(model_tbl):
                with st.expander("查看回归结果明细（控制地区和年份差异后）"):
                    m_show = model_tbl[
                        ~model_tbl["term"].astype(str).str.startswith("C(") & (model_tbl["term"] != "Intercept")
                    ].copy()
                    m_show["term"] = m_show["term"].map(var_cn)
                    st.dataframe(m_show.rename(columns=COLUMN_CN), width="stretch", hide_index=True)
            assoc_report = read_text(OUTPUTS / "association_results.md")
            if assoc_report:
                with st.expander("查看完整分析报告"):
                    st.markdown(assoc_report)
            status = llm.get_llm_status(current_llm_key() or None)
            if status["configured"]:
                if st.button("用 DeepSeek 生成解读草稿（可选）", key="btn_ai_interpret"):
                    ctx = [f"议题：{topic.get('name', '')}", f"关键词：{'、'.join(protocol.get('keywords') or [])}"]
                    desc = read_text(OUTPUTS / "descriptive_report.md")
                    if desc:
                        ctx.append("## 描述统计\n" + desc[:4000])
                    assoc = read_text(OUTPUTS / "association_results.md")
                    ctx.append("## 差异因素分析\n" + (assoc[:3500] if assoc else "未运行或无外部数据。"))
                    try:
                        with st.spinner("正在生成…"):
                            content, model = llm.draft_interpretation("\n\n".join(ctx), api_key=current_llm_key() or None)
                        OUTPUTS.mkdir(parents=True, exist_ok=True)
                        header = f"> 以下内容由 DeepSeek（{model}）生成，仅供起草参考，需研究者核对。\n\n"
                        (OUTPUTS / "ai_interpretation.md").write_text(header + content, encoding="utf-8")
                        st.success("已生成并保存。")
                    except Exception as e:
                        st.error(f"生成失败：{e}")
            else:
                st.caption("配置智能层后，可让 DeepSeek 在此生成解读草稿（可选）。")
            ai_text = read_text(OUTPUTS / "ai_interpretation.md")
            if ai_text:
                render_result_card(ai_text, "result_card_ai", "解读草稿（AI 生成，供参考）")

    # ================= 原文证据 =================
    if wpage == "原文证据":
        st.subheader("原文证据")
        st.caption("查看指标背后的原文句子和计算过程。")
        if evidence is None or not len(evidence):
            st.info("尚无原文证据。请先完成语料检查和文本测量。")
        else:
            ev = evidence.copy()
            if "region" not in ev.columns:
                ev["region"] = ""
            ev["region_label"] = ev["region"].fillna("").astype(str).str.strip().replace("", "未标注")
            ev["year_label"] = ev["year"].apply(year_label) if "year" in ev.columns else "未标注"
            c1, c2, c3 = st.columns(3)
            kw = c1.selectbox("关键词", ["全部"] + sorted(ev["keyword"].dropna().astype(str).unique().tolist()))
            reg = c2.selectbox("地区", ["全部"] + sorted(ev["region_label"].unique().tolist()))
            sub = ev.copy()
            if kw != "全部":
                sub = sub[sub["keyword"] == kw]
            if reg != "全部":
                sub = sub[sub["region_label"] == reg]
            yr = c3.selectbox("年份", ["全部"] + sorted(sub["year_label"].unique().tolist()))
            if yr != "全部":
                sub = sub[sub["year_label"] == yr]
            if not len(sub):
                st.info("当前筛选条件下没有命中记录。")
            else:
                st.markdown(f"**筛选结果（{len(sub)} 条命中记录）**")
                st.dataframe(display_table(sub, ["doc_id", "region", "year", "keyword", "hit_count"]),
                             width="stretch", hide_index=True, height=min(280, 42 * len(sub) + 60))
                doc_ids = sub["doc_id"].dropna().astype(str).unique().tolist()
                doc_sel = st.selectbox("选择一篇文档查看计算过程与原文", doc_ids)
                doc_sub = sub[sub["doc_id"].astype(str) == doc_sel]
                if doc_metrics is not None:
                    row = doc_metrics[doc_metrics["doc_id"].astype(str) == doc_sel]
                    if len(row):
                        d = row.iloc[0]
                        st.markdown(f"**{doc_sel}** ｜ 文件：{d['file_name']}")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("有效字数", int(d["effective_char_count"]))
                        m2.metric("关键词命中次数", int(d["keyword_hits"]))
                        m3.metric("每万字密度", f"{float(d['topic_per_10k']):.4f}")
                        m4.metric("议题句占比", f"{float(d['topic_sentence_share']):.2%}")
                        st.caption(f"计算过程：{int(d['keyword_hits'])} ÷ {int(d['effective_char_count'])} × 10000 = {d['topic_per_10k']}；"
                                   f"议题句 {int(d['topic_sentence_count'])} / 总句数 {int(d['sentence_count'])}。")
                st.markdown("**命中的原文句子**")
                for _, r in doc_sub.iterrows():
                    sents = [s.strip() for s in str(r["evidence_sentences"]).split(" || ") if s.strip()]
                    st.markdown(f"- 关键词“{r['keyword']}”（命中 {int(r['hit_count'])} 次）")
                    for s in sents[:3]:
                        st.markdown(f"  > {s}")
                    if len(sents) > 3:
                        st.caption("该关键词命中句子较多，仅展示前 3 句。")

    # ================= 设置与导出 =================
    if wpage == "设置与导出":
        st.subheader("运行全部流程")
        st.caption("按顺序执行：语料检查 → 文本测量 → 外部数据 → 差异分析 → 导出。")
        if st.button("运行全部流程", type="primary", key="btn_run_all"):
            with st.spinner("正在运行…"):
                summary = agent.run_all()
            st.success(f"运行完成，总体状态：{STATUS_CN.get(summary['status'], summary['status'])}")
            for k, res in summary["steps"].items():
                st.write(f"- {STEP_LABELS.get(k, k)}：{STATUS_CN.get(res.get('status'), res.get('status'))}")
            run_log = agent.read_run_log()
        run_log = agent.read_run_log()
        if run_log:
            with st.expander(f"查看运行记录（{run_log.get('run_at', '')}）"):
                rows = []
                for k in STEP_ORDER:
                    res = run_log.get("steps", {}).get(k)
                    if res:
                        rows.append({"步骤": STEP_LABELS.get(k, k),
                                     "状态": STATUS_CN.get(res.get("status"), res.get("status")),
                                     "提示": "；".join(res.get("warnings", [])),
                                     "错误": "；".join(res.get("errors", []))})
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        with st.expander("查看全部研究项目"):
            projects_table(active_path)

        st.divider()
        st.subheader("研究设置")
        st.caption("修改关键词或研究问题后，需要重新运行后续步骤。")
        kws_now = "、".join(protocol.get("keywords") or [])
        with st.form("edit_project"):
            q_val = st.text_area("研究问题", value=topic.get("research_question", ""), height=80)
            k_val = st.text_area("关键词（逗号、顿号或换行分隔）", value=kws_now, height=110)
            saved_form = st.form_submit_button("保存修改", type="primary")
        if saved_form:
            try:
                protocols.update_research_question(active_path, research_question=q_val, definition=topic.get("definition", ""))
                protocols.update_keywords(active_path, protocols.parse_keywords(k_val))
                st.success("已保存。")
                st.rerun()
            except Exception as e:
                st.error(f"保存失败：{e}")
        st.caption(f"语料来源：{safe_path_text(protocol['ingest']['corpus_dir'])}")

        st.divider()
        st.subheader("导出研究包")
        st.caption("打包配置、数据、图表、报告和运行记录。")
        if st.button("导出研究包", type="primary", key="btn_export"):
            with st.spinner("正在打包…"):
                res = agent.run_step("export_research_package")
            show_step_result(res)
        zip_path = OUTPUTS / "research_package.zip"
        pkg_path = OUTPUTS / "research_package"
        if zip_path.exists():
            st.download_button("下载研究包（ZIP）", zip_path.read_bytes(), file_name="research_package.zip")
            files = sorted(str(p.relative_to(pkg_path)).replace("\\", "/") for p in pkg_path.rglob("*") if p.is_file())
            with st.expander("查看文件列表"):
                st.write("\n".join(f"- {f}" for f in files))

        st.divider()
        with st.expander("删除当前研究（谨慎操作）"):
            st.caption("删除后，该研究的配置、上传语料、分析结果和导出包都会被移除；内置资料库不受影响。")
            confirm = st.text_input(f"输入议题名称“{topic.get('name', '')}”确认删除",
                                    key=f"delete_confirm_{project_key}")
            if st.button("删除当前研究", key="btn_delete_project"):
                if confirm.strip() != topic.get("name", ""):
                    st.error("输入的议题名称不匹配，未删除。")
                else:
                    try:
                        info = protocols.delete_protocol(ROOT, active_path)
                        st.session_state["_pending_reset_widgets"] = True
                        st.session_state["_flash_success"] = f"已删除研究“{info['name']}”。"
                        st.rerun()
                    except Exception as e:
                        st.error(f"删除失败：{e}")


# ---------------- 常用资料库 ----------------
def render_resources():
    st.title("常用资料库")
    st.caption("提供原始语料、统计数据和参考词表，不预设研究题目。")

    st.subheader("1. 政府工作报告（2015—2025）")
    ov = resources.corpus_overview(ROOT)
    if ov["exists"]:
        st.write(f"- 文件数：{ov['files']} 份；年份：{ov['years'][0]}—{ov['years'][1]}；单位：{ov['regions']} 个（含国务院）")
        st.caption("文件命名：年份_地区.md。新建研究时可选择“使用内置政府工作报告”；国务院报告自动单列。")
    else:
        st.warning("内置语料不存在。")

    st.divider()
    st.subheader("2. 省域宏观统计（2015—2025）")
    so = resources.stats_overview(ROOT)
    if so["exists"]:
        st.write(f"- {so['rows']} 行（{so['provinces']} 个省份 × {so['year_min']}—{so['year_max']}）")
        st.write("- 变量：" + "、".join(f"`{c}`" for c in so["columns"]))
        df_stats = read_csv(so["path"])
        if df_stats is not None:
            st.dataframe(df_stats.head(20), width="stretch")
        st.download_button("下载 CSV", so["path"].read_bytes(), file_name=so["path"].name)
        if agent is not None:
            if st.button("复制到当前项目", key="btn_copy_stats"):
                try:
                    resources.copy_stats_to_project(ROOT, protocol)
                    st.success("已复制到当前项目的外部数据目录。")
                except Exception as e:
                    st.error(f"复制失败：{e}")
        else:
            st.caption("创建研究项目后可复制到项目外部数据目录。")
        doc_path = resources.builtin_stats_doc(ROOT)
        if doc_path.exists():
            with st.expander("数据来源与口径"):
                st.markdown(read_text(doc_path))
    else:
        st.warning("内置统计数据不存在。")

    st.divider()
    st.subheader("3. 参考词表")
    st.caption("仅供参考。新建研究时可将词表填入关键词输入框，再按需修改。")
    dicts = resources.list_dictionaries(ROOT)
    if dicts:
        for d in dicts:
            with st.expander(f"{d['label']}（{len(d['keywords'])} 词）"):
                st.write("、".join(d["keywords"]))
    else:
        st.info("暂无参考词表。")


# ---------------- 页面分发 ----------------
if nav == "常用资料库":
    render_resources()
else:
    if show_new or agent is None:
        render_new_research()
    else:
        render_workspace()
