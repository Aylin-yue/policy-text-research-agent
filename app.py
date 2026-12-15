# -*- coding: utf-8 -*-
"""Streamlit 界面：通用政策文本研究 Agent。"""
import io
import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from workflows import generic as generic_flow
from workflows import llm, protocols, reporting, resources, validation
from workflows import state as run_state
from workflows.agent import ResearchWorkflowAgent, STEP_ORDER, STEP_LABELS

# APP_ROOT：只读的应用目录（代码、内置语料、内置词表、基础配置）
# WORK_ROOT：可写的工作区。本地模式 = APP_ROOT；云端演示模式 = 每个浏览器会话独立的临时目录，
#            避免不同访问者共享项目、互相看到或删除对方的数据。
APP_ROOT = Path(__file__).resolve().parent
ROOT = APP_ROOT
NEW_OPTION = "＋ 新建研究"
MAX_UPLOAD_FILES = 50
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SESSION_TTL_HOURS = 24
STATE_CN = {
    "not_run": "未运行", "ok": "已完成", "warning": "已完成（有提示）",
    "waiting_data": "等待数据", "error": "出错", "skipped": "已跳过",
    "stale": "已过期",
}
STATE_ICON = {
    "not_run": "⬜", "ok": "✅", "warning": "⚠️", "waiting_data": "⏸️",
    "error": "❌", "skipped": "⏭️", "stale": "🔄",
}
PAGE_OPTIONS = ["数据生产", "外部与关联", "研究概览", "原文证据", "设置与导出"]
OLD_PAGE_MAP = {
    "研究结果": "研究概览", "语料检查": "数据生产", "文本测量": "数据生产",
    "外部数据": "外部与关联", "差异分析": "外部与关联",
}
PAGE_FOR_STEP = {
    "ingest_and_validate_corpus": "数据生产",
    "build_attention_dataset": "数据生产",
    "merge_external_panel": "外部与关联",
    "run_descriptive_analysis": "研究概览",
    "run_preregistered_models": "外部与关联",
    "run_robustness_checks": "外部与关联",
    "export_research_package": "设置与导出",
}


def _d2(v):
    """结论文字里密度统一保留 2 位小数。"""
    try:
        return f"{float(v):.2f}"
    except Exception:
        return "—"


def is_cloud_mode():
    """云端演示模式判定：环境变量显式指定 > Streamlit Cloud 环境变量 > /mount/src 路径。"""
    override = (os.environ.get("POLICY_AGENT_MODE") or "").strip().lower()
    if override in ("cloud", "local"):
        return override == "cloud"
    if os.environ.get("STREAMLIT_SHARING_MODE") or os.environ.get("STREAMLIT_CLOUD"):
        return True
    return str(APP_ROOT).replace("\\", "/").startswith("/mount/src")


CLOUD_MODE = is_cloud_mode()


def _init_work_root(work: Path):
    """确保会话工作区里有基础配置副本（供新建项目复制模板、加载预设模型配置）。"""
    (work / "configs").mkdir(parents=True, exist_ok=True)
    for name in ("research_protocol_v1.yaml", "preregistered_models_v1.yaml"):
        src = APP_ROOT / "configs" / name
        dst = work / "configs" / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def _cleanup_old_sessions(base: Path):
    try:
        now = time.time()
        for d in base.iterdir():
            if d.is_dir() and now - d.stat().st_mtime > SESSION_TTL_HOURS * 3600:
                shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


def get_work_root():
    if not CLOUD_MODE:
        return APP_ROOT
    sid = st.session_state.get("session_id")
    base = Path(tempfile.gettempdir()) / "policy_agent_sessions"
    if not sid:
        sid = uuid.uuid4().hex[:12]
        st.session_state["session_id"] = sid
        _cleanup_old_sessions(base)
    work = base / sid
    _init_work_root(work)
    return work


st.set_page_config(page_title="政策文本研究 Agent", layout="wide")
st.markdown("""
<style>
:root {
    --pa-bg: #f6f7fb; --pa-card: #ffffff; --pa-ink: #111827; --pa-text: #374151;
    --pa-muted: #6b7280; --pa-line: #e5e7eb; --pa-line-soft: #eef1f5;
    --pa-primary: #2563eb; --pa-primary-dark: #1d4ed8; --pa-radius: 12px;
}
html, body, .stApp, button, input, textarea, select {
    font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans SC", "Segoe UI", -apple-system, sans-serif;
}
.stApp { background: var(--pa-bg); color: var(--pa-text); }
.block-container { padding-top: 1.6rem; padding-bottom: 3.4rem; max-width: 1160px; }
h1, h2, h3, h4 { color: var(--pa-ink); letter-spacing: -0.01em; }
h1 { font-size: 1.65rem !important; font-weight: 700; padding-bottom: 0.1rem; }
h2 { font-size: 1.18rem !important; font-weight: 650; margin-top: 0.3rem; }
h3 { font-size: 1.02rem !important; font-weight: 650; }
p, li, .stMarkdown { font-size: 0.93rem; line-height: 1.68; }
[data-testid="stCaptionContainer"] { color: var(--pa-muted); font-size: 0.82rem; }

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--pa-line-soft); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] hr { margin: 0.65rem 0; border-color: var(--pa-line-soft); }

/* ---------- 按钮：次级按钮安静，只有主按钮突出 ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
    border-radius: 8px; font-weight: 600; font-size: 0.88rem; padding: 0.4rem 0.95rem;
    border: 1px solid #d7dee8; background: #ffffff; color: #334155;
    box-shadow: none; transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #a9c4f5; color: var(--pa-primary-dark); background: #f7faff;
}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: var(--pa-primary) !important; border: 1px solid var(--pa-primary) !important;
    color: #ffffff !important; box-shadow: 0 1px 2px rgba(37, 99, 235, 0.18);
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background: var(--pa-primary-dark) !important; border-color: var(--pa-primary-dark) !important; color: #ffffff !important;
}
button:disabled { opacity: 0.45 !important; }

/* ---------- 卡片与指标 ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--pa-line); border-radius: var(--pa-radius); background: var(--pa-card);
    box-shadow: 0 1px 2px rgba(17, 24, 39, 0.035); padding: 1rem 1.15rem;
}
[data-testid="stMetric"] {
    background: #fbfcfe; border: 1px solid var(--pa-line-soft); border-radius: 10px; padding: 9px 12px;
}
[data-testid="stMetricValue"] { font-size: 1.25rem; color: var(--pa-ink); font-weight: 700; }
[data-testid="stMetricLabel"] { color: var(--pa-muted); font-size: 0.8rem; }

/* ---------- 页面切换 pills / 分段控件 ---------- */
[data-testid="stPills"] button, .stPills button {
    border-radius: 999px !important; padding: 0.28rem 0.8rem !important; font-size: 0.86rem !important;
    border: 1px solid transparent !important; background: transparent !important;
    color: var(--pa-muted) !important; font-weight: 500 !important;
}
[data-testid="stPills"] button:hover { background: #eef2f8 !important; color: #334155 !important; }
[data-testid="stPills"] button[aria-checked="true"], [data-testid="stPills"] button[kind="pillsActive"],
[data-testid="stPills"] button[aria-selected="true"] {
    background: #e8f0fe !important; color: var(--pa-primary-dark) !important;
    border-color: transparent !important; font-weight: 650 !important;
}
[data-testid="stSegmentedControl"] button { border-radius: 7px !important; font-size: 0.84rem !important; }

/* ---------- 折叠面板：标题栏明显可点击 ---------- */
[data-testid="stExpander"] details {
    border: 1px solid var(--pa-line); border-radius: 10px; background: #ffffff;
    box-shadow: none; margin-bottom: 0.55rem; overflow: hidden;
}
[data-testid="stExpander"] summary {
    padding: 0.6rem 0.85rem; font-weight: 600; font-size: 0.89rem; color: #334155;
    background: #fafbfd; cursor: pointer;
}
[data-testid="stExpander"] summary:hover { background: #f1f5fb; color: var(--pa-primary-dark); }
[data-testid="stExpander"] details[open] summary { border-bottom: 1px solid var(--pa-line-soft); }

[data-testid="stAlert"] { border-radius: 10px; font-size: 0.9rem; }
[data-testid="stDataFrame"] { border-radius: 10px; border: 1px solid var(--pa-line-soft); }

/* ---------- 文字卡片：规整的浅蓝矩形 + 小圆角，无额外修饰 ---------- */
div[class*="st-key-result_card_"] {
    background: #eef5ff; border: none; border-radius: 10px;
    padding: 14px 18px; margin: 6px 0 14px 0; line-height: 1.7;
    gap: 0.45rem !important;
}
div[class*="st-key-result_card_"] > div { gap: 0.45rem !important; }
div[class*="st-key-result_card_"] h3 {
    color: #1e4e8c; margin: 0 0 0.3rem 0; padding: 0; font-size: 0.95rem; font-weight: 650;
    line-height: 1.4;
}
div[class*="st-key-result_card_"] h4 { color: #1e4e8c; margin: 0.55rem 0 0.2rem 0; font-size: 0.9rem; }
div[class*="st-key-result_card_"] p, div[class*="st-key-result_card_"] li {
    color: #1f3b5c; font-size: 0.9rem; margin-top: 0; margin-bottom: 0.15rem;
}
div[class*="st-key-result_card_"] ul { margin-top: 0; margin-bottom: 0.15rem; padding-left: 1.1rem; }
div[class*="st-key-result_card_"] li { margin-bottom: 0.12rem; }

/* ---------- 区块标题与淡色状态徽标 ---------- */
.pa-sec { display: flex; align-items: center; gap: 8px; margin: 0.2rem 0 0.15rem 0; }
.pa-sec-title { font-size: 1.06rem; font-weight: 650; color: var(--pa-ink); }
.pa-badge { font-size: 0.72rem; font-weight: 600; padding: 1px 8px; border-radius: 999px; line-height: 1.7; }
.pa-badge.ok { color: #3f7d5a; background: #edf6f0; }
.pa-badge.warning { color: #9a6b2f; background: #fbf3e4; }
.pa-badge.waiting_data { color: #5b7aa3; background: #eef4fb; }
.pa-badge.error, .pa-badge.stale { color: #a35a5a; background: #faeeee; }
.pa-badge.not_run, .pa-badge.skipped { color: #8a94a3; background: #f1f3f6; }

/* ---------- 全部运行按钮下方的一行淡色进度 ---------- */
.pa-progress { font-size: 0.78rem; line-height: 1.9; margin-top: 2px; color: #8a94a3; }
.pa-progress .pa-pitem { display: inline-block; margin-right: 14px; white-space: nowrap; }
.pa-progress .pa-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 5px; vertical-align: 1px; background: #c5ccd6; }
.pa-progress .pa-pitem.ok { color: #6b8f7a; }
.pa-progress .pa-pitem.ok .pa-dot { background: #8fbf9f; }
.pa-progress .pa-pitem.warning { color: #a8854f; }
.pa-progress .pa-pitem.warning .pa-dot { background: #d9b37a; }
.pa-progress .pa-pitem.waiting_data { color: #6f8aae; }
.pa-progress .pa-pitem.waiting_data .pa-dot { background: #9ab4d6; }
.pa-progress .pa-pitem.error, .pa-progress .pa-pitem.stale { color: #a35a5a; }
.pa-progress .pa-pitem.error .pa-dot, .pa-progress .pa-pitem.stale .pa-dot { background: #cf9a9a; }
.pa-progress .pa-pitem.not_run, .pa-progress .pa-pitem.skipped { color: #9aa5b1; }
.pa-progress .pa-pitem.not_run .pa-dot, .pa-progress .pa-pitem.skipped .pa-dot { background: #ccd3dc; }
</style>
""", unsafe_allow_html=True)

WORK_ROOT = get_work_root()

# 在创建/删除项目后的下一次刷新中、widget 创建前重置状态
if st.session_state.pop("_pending_reset_widgets", False):
    for _k in list(st.session_state.keys()):
        if _k.startswith("delete_confirm_"):
            st.session_state.pop(_k, None)
    for _k in ["new_topic_name", "new_topic_question", "new_topic_hypotheses", "new_topic_keywords",
               "new_topic_dir", "new_topic_dict_choice", "topic_suggestion", "ai_question", "ai_sample",
               "new_topic_uploader", "new_corpus_mode", "new_keyword_origin", "ai_confirm"]:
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
    return st.session_state.get("llm_api_key") or ""


def safe_path_text(value):
    """界面中不展示本机绝对路径（避免泄露用户名等本地信息）。"""
    if not value:
        return ""
    p = Path(str(value))
    if p.is_absolute():
        for base in (APP_ROOT, WORK_ROOT):
            try:
                rel = p.resolve().relative_to(Path(base).resolve()).as_posix()
                if base is WORK_ROOT and CLOUD_MODE:
                    return "会话临时目录/" + rel if rel != "." else "会话临时目录"
                return rel
            except Exception:
                continue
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
    "stale": "已过期（需重新运行）", "not_run": "未运行",
}
COUNT_CN = {
    "files": "扫描文件", "included_docs": "纳入文档", "region_docs": "地区文档",
    "central_docs": "中央/上级单列", "manual_rows": "需处理记录", "with_year": "带年份",
    "with_region": "带地区", "docs": "文档数", "region_year_rows": "地区—年份行",
    "evidence_rows": "证据行", "province_rows": "省份—年份行", "central_rows": "国务院行",
    "rows": "观测行", "provinces": "省级单位", "missing_rows": "缺失格", "year_rows": "年度行",
    "region_rows": "地区行", "files_copied": "复制文件", "package_files": "研究包文件",
    "zip_files": "ZIP 条目", "config_files": "配置副本", "stale_steps": "过期步骤",
    "external_rows": "外部数据行", "matched": "匹配行", "unmatched_external": "未匹配外部行",
    "attention_without_external": "无外部数据行", "correlations": "相关变量",
    "predictors": "分析变量", "models_run": "估计模型", "included_province_rows": "纳入省级行",
    "missing": "缺年登记",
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
    status = res.get("status")
    label = STATUS_CN.get(status, status)
    if status == "error":
        st.error(f"运行状态：{label}")
    elif status == "warning":
        st.warning(f"运行状态：{label}（有提示，见下）")
    elif status in ("waiting_data", "skipped"):
        st.info(f"运行状态：{label}")
    else:
        st.success(f"运行状态：{label}")
    if res.get("errors"):
        st.error("；".join(res["errors"]))
    if res.get("warnings"):
        st.warning("；".join(res["warnings"]))
    counts = res.get("counts") or {}
    items = [f"{COUNT_CN.get(k, k)}：{v}" for k, v in counts.items()
             if isinstance(v, (int, float, str)) and not isinstance(v, bool)]
    if items:
        st.caption("统计：" + "；".join(items))
    if res.get("outputs"):
        names = []
        for o in res["outputs"]:
            p = Path(o)
            names.append(OUTPUT_LABELS.get(p.name, "结果文件"))
        st.caption("已生成：" + "、".join(dict.fromkeys(names)))


def section_header(title, state=None, desc=None):
    """统一的区块标题 + 淡色状态徽标（不抢主内容注意力）。"""
    badge = ""
    if state:
        badge = f'<span class="pa-badge {state}">{STATE_CN.get(state, state)}</span>'
    st.markdown(f'<div class="pa-sec"><span class="pa-sec-title">{title}</span>{badge}</div>',
                unsafe_allow_html=True)
    if desc:
        st.caption(desc)


def progress_html(step_states):
    """全部运行按钮下方的一行淡色进度条（点 + 步骤名）。"""
    items = []
    for s in STEP_ORDER:
        stt = step_states.get(s, {}).get("state", "not_run")
        items.append(f'<span class="pa-pitem {stt}"><span class="pa-dot"></span>'
                     f'{SHORT_STEP_LABELS.get(s, s)}</span>')
    return '<div class="pa-progress">' + "".join(items) + "</div>"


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
        st.write("状态：" + (f"已启用（DeepSeek · {status['model']}）" if status["configured"] else "未启用"))
        st.caption("不启用也可完成全部测量、对比、关联分析和导出。启用后可用 DeepSeek 生成关键词建议与解读草稿。")
        key_in = st.text_input("本次会话 Key（DeepSeek）", type="password", key="sb_llm_key")
        c1, c2 = st.columns(2)
        if c1.button("启用", key="sb_enable_key"):
            if key_in.strip():
                st.session_state["llm_api_key"] = key_in.strip()
                st.rerun()
        if c2.button("清除", key="sb_clear_key"):
            st.session_state.pop("llm_api_key", None)
            st.rerun()
        st.caption("也可通过环境变量 DEEPSEEK_API_KEY 配置；可用 DEEPSEEK_MODEL 指定模型（默认 deepseek-chat）。")


# ---------------- 侧边栏 ----------------
projects = protocols.list_protocols(WORK_ROOT)
project_paths = [p["path"] for p in projects]
project_labels = [p["label"] for p in projects]
# 当前激活的项目保存在本次浏览器会话中，不再写全局文件，避免多用户互相覆盖
active_path = st.session_state.get("active_protocol_path")
active_path = Path(active_path) if active_path else None
if active_path not in project_paths:
    active_path = project_paths[0] if project_paths else None
    if active_path is not None:
        st.session_state["active_protocol_path"] = str(active_path)

st.sidebar.markdown(
    '<div style="padding:2px 0 10px 0;">'
    '<div style="font-size:1.22rem;font-weight:750;color:#0f172a;line-height:1.25;">政策文本研究 Agent</div>'
    '<div style="font-size:.72rem;color:#7c93b5;letter-spacing:.09em;margin-top:3px;">POLICY TEXT ANALYSIS WORKBENCH</div>'
    '</div>', unsafe_allow_html=True)
if CLOUD_MODE:
    st.sidebar.warning("云端演示模式：研究项目与上传文件只保存在当前浏览器会话的临时目录中，"
                       "不会永久保存；请及时在“设置与导出”下载研究包。")
nav = st.sidebar.radio("导航", ["我的研究", "常用资料库"])

show_new = False
if nav == "我的研究":
    options = project_labels + [NEW_OPTION]
    default_idx = project_paths.index(active_path) if active_path in project_paths else len(options) - 1
    # 创建/删除项目后，在 widget 创建前应用新的选中项（不能在按钮回调里直接改已创建 widget 的 key）
    pending_sel = st.session_state.pop("_pending_project_selector", None)
    if pending_sel in options:
        st.session_state["project_selector"] = pending_sel
    sel = st.sidebar.selectbox("研究项目", options, index=default_idx, key="project_selector")
    if sel == NEW_OPTION:
        show_new = True
    else:
        sel_idx = project_labels.index(sel)
        active_path = project_paths[sel_idx]
        st.session_state["active_protocol_path"] = str(active_path)
    st.sidebar.caption("新建的研究会保存在此列表中（仅当前会话可见）。")

llm_settings_block()

agent = ResearchWorkflowAgent(active_path, project_root=WORK_ROOT) if active_path else None
protocol = agent.protocol if agent else None
PROCESSED = WORK_ROOT / protocol["outputs"]["processed_dir"] if protocol else None
OUTPUTS = WORK_ROOT / protocol["outputs"]["outputs_dir"] if protocol else None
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
            ai_confirm = st.checkbox("我已人工核对上述 AI 建议的关键词与口径，同意将其填入表单",
                                     key="ai_confirm")
            if st.button("填入下方表单", key="btn_adopt_suggestion", disabled=not ai_confirm):
                st.session_state["new_topic_name"] = sug.get("name", "")
                st.session_state["new_topic_question"] = sug.get("definition", "") or ai_q
                st.session_state["new_topic_keywords"] = "、".join(sug.get("keywords", []))
                st.session_state["new_keyword_origin"] = {
                    "source": "llm_suggestion",
                    "note": f"LLM 建议，模型 {llm_status.get('model', '')}，人工确认于表单",
                }
                st.rerun()

    for k in ["new_topic_name", "new_topic_question", "new_topic_hypotheses", "new_topic_keywords", "new_topic_dir"]:
        if k not in st.session_state:
            st.session_state[k] = ""

    left, right = st.columns([1.12, 0.88], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("1 · 研究问题与关键词")
            new_name = st.text_input("议题名称", key="new_topic_name")
            new_question = st.text_area("研究问题（可选）", key="new_topic_question", height=80)
            new_hypotheses = st.text_area("研究假设（可选，作为预注册记录）", key="new_topic_hypotheses", height=80,
                                          help="例如：H1 各地议题密度存在显著差异；H2 资源禀赋与密度正相关。将写入协议并随研究包导出。")

            dicts = resources.list_dictionaries(APP_ROOT)
            dc1, dc2 = st.columns([3, 1])
            dict_opts = ["不使用参考词表"] + [f"{d['label']}（{len(d['keywords'])} 词）" for d in dicts]
            chosen = dc1.selectbox("参考词表（可选）", dict_opts, key="new_topic_dict_choice")
            if dc2.button("填入关键词", key="btn_fill_keywords"):
                if chosen != "不使用参考词表":
                    idx = dict_opts.index(chosen) - 1
                    st.session_state["new_topic_keywords"] = dicts[idx]["keywords_text"]
                    st.session_state["new_keyword_origin"] = {
                        "source": "reference_dict", "note": f"参考词表：{dicts[idx]['label']}"}
                    st.rerun()
            new_keywords = st.text_area("关键词（至少 1 个，用逗号、顿号或换行分隔）", key="new_topic_keywords", height=110)
            kw_origin = st.session_state.get("new_keyword_origin") or {"source": "manual", "note": ""}
            origin_cn = {"manual": "研究者手工输入", "reference_dict": "参考词表填入（可修改）",
                         "llm_suggestion": "AI 建议（已人工确认）"}
            st.caption(f"词典来源将记录为：{origin_cn.get(kw_origin.get('source'), '研究者手工输入')}"
                       + (f"（{kw_origin.get('note')}）" if kw_origin.get("note") else ""))

    with right:
        with st.container(border=True):
            st.subheader("2 · 导入政策文本")
            ov = resources.corpus_overview(APP_ROOT)
            builtin_label = (f"使用内置政府工作报告（{ov['years'][0]}—{ov['years'][1]}，{ov['files']} 份）"
                             if ov.get("exists") and ov.get("years") and ov["years"][0] is not None
                             else "使用内置政府工作报告")
            src_options = ["上传文件"] + ([] if CLOUD_MODE else ["填写本地目录"]) + [builtin_label]
            src_mode = st.radio("语料来源", src_options, horizontal=True, key="new_corpus_mode")
            uploaded = None
            corpus_input = ""
            if src_mode == "上传文件":
                uploaded = st.file_uploader("上传政策文本（.md / .txt / .docx / .csv，可多选）",
                                            type=["md", "txt", "docx", "csv"], accept_multiple_files=True,
                                            key="new_topic_uploader")
                st.caption("CSV 每行一篇文本；文本列名可用 text、content 或 正文，也可包含 province/region 与 year 列。"
                           f"单次最多 {MAX_UPLOAD_FILES} 个文件、单文件不超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB。")
            elif src_mode == "填写本地目录":
                corpus_input = st.text_input("语料目录", key="new_topic_dir", placeholder="例如：D:/文本数据/reports")
            else:
                st.caption(f"内置语料：{ov['files']} 份，{ov['years'][0]}—{ov['years'][1]} 年，{ov['regions']} 个单位（含国务院）。")

    st.write("")

    if st.button("创建研究", type="primary", key="btn_create_project"):
        if not uploaded and not corpus_input.strip() and src_mode != builtin_label:
            st.error("请上传文件、填写本地目录，或选择内置语料。")
            return
        if uploaded:
            if len(uploaded) > MAX_UPLOAD_FILES:
                st.error(f"上传文件过多（{len(uploaded)} 个），单次最多 {MAX_UPLOAD_FILES} 个，请分批建立研究。")
                return
            too_big = [f.name for f in uploaded if len(f.getvalue()) > MAX_UPLOAD_BYTES]
            if too_big:
                st.error("以下文件超过大小限制（单文件 "
                         f"{MAX_UPLOAD_BYTES // (1024 * 1024)}MB）：" + "、".join(too_big))
                return
        try:
            kws = protocols.parse_keywords(new_keywords)
            if not new_name.strip():
                st.error("请填写议题名称。")
                return
            if not kws:
                st.error("请至少填写一个关键词。")
                return
            if src_mode == builtin_label:
                use_corpus = str(resources.builtin_reports_dir(APP_ROOT))
            elif src_mode == "填写本地目录":
                use_corpus = corpus_input.strip()
                cand = Path(use_corpus).expanduser()
                if not cand.is_absolute():
                    cand = WORK_ROOT / cand
                if not cand.is_dir():
                    st.error(f"语料目录不存在：{use_corpus}")
                    return
                if CLOUD_MODE:
                    allowed = [WORK_ROOT.resolve(), (APP_ROOT / "resources").resolve()]
                    try:
                        cand_res = cand.resolve()
                        if not any(cand_res == a or a in cand_res.parents for a in allowed):
                            st.error("云端模式下只能使用会话目录或内置语料，请改用上传文件。")
                            return
                    except Exception:
                        st.error("语料目录校验失败。")
                        return
            else:
                use_corpus = None
            proto_path, project_dir = protocols.create_generic_protocol(
                WORK_ROOT, name=new_name, research_question=new_question, keywords=kws, corpus_dir=use_corpus,
                keyword_source=kw_origin.get("source", "manual"), keyword_source_note=kw_origin.get("note", ""),
                hypotheses=new_hypotheses)
            saved = 0
            if uploaded:
                cdir = project_dir / "corpus"
                cdir.mkdir(parents=True, exist_ok=True)
                for f in uploaded:
                    (cdir / Path(f.name).name).write_bytes(f.getvalue())
                    saved += 1
            st.session_state["active_protocol_path"] = str(proto_path.resolve())
            # 直接锁定左侧选择框与项目页面，创建后无需再手动选一次项目
            short_id = proto_path.stem.replace("topic_", "")
            st.session_state["_pending_project_selector"] = f"{new_name.strip()}（{short_id}）"
            st.session_state[f"workspace_page_{proto_path.stem}"] = "数据生产"
            st.session_state.pop("new_keyword_origin", None)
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
    proc = WORK_ROOT / d.get("outputs", {}).get("processed_dir", "")
    out = WORK_ROOT / d.get("outputs", {}).get("outputs_dir", "")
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


def _short_region(name):
    """图表坐标轴用的地名简称（北京 / 内蒙古 / 广西），表格里仍用全称。"""
    s = str(name or "").strip()
    for suf in ("维吾尔自治区", "壮族自治区", "回族自治区", "自治区", "特别行政区", "省", "市"):
        if s.endswith(suf) and len(s) > len(suf):
            return s[:-len(suf)]
    return s


def show_plot(fig, key, height=None):
    """统一的图表排版：标题左对齐、图例靠右、留足上方与下方间距，避免标题/图例/坐标标签挤在一起。"""
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Microsoft YaHei, PingFang SC, Noto Sans SC, Arial, sans-serif", size=12, color="#334155"),
        title=dict(x=0, xanchor="left", y=0.98, yanchor="top", font=dict(size=15, color="#111827")),
        margin=dict(l=10, r=24, t=78, b=64),
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right",
                    font=dict(size=11), bgcolor="rgba(255,255,255,0.65)"),
    )
    fig.update_xaxes(title_standoff=10, tickfont=dict(size=11))
    fig.update_yaxes(title_standoff=10, tickfont=dict(size=11))
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False, "displaylogo": False})


def year_region_conclusion(panel, year):
    sub = panel[panel["year"] == year].sort_values("topic_per_10k", ascending=False).reset_index(drop=True)
    if not len(sub):
        return "该年份没有可比较的地区数据。"
    top, bottom = sub.iloc[0], sub.iloc[-1]
    lines = [f"- **{year} 年重视程度最高**：{top['region']}（每万字 **{_d2(top['topic_per_10k'])}**）。"]
    if len(sub) >= 3:
        lines.append(f"- 其次：{sub.iloc[1]['region']}（{_d2(sub.iloc[1]['topic_per_10k'])}）、"
                     f"{sub.iloc[2]['region']}（{_d2(sub.iloc[2]['topic_per_10k'])}）。")
    lines.append(f"- **最低**：{bottom['region']}（{_d2(bottom['topic_per_10k'])}）。")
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
        f"- **{int(first['year'])} 年**：{int(first['n_regions'])} 个省份，均值 **{_d2(first['mean'])}**，"
        f"中位数 {_d2(first['median'])}，零命中省份 {int(first['zero_count'])} 个。",
        f"- **{int(last['year'])} 年**：{int(last['n_regions'])} 个省份，均值 **{_d2(last['mean'])}**，"
        f"中位数 {_d2(last['median'])}，零命中省份 {int(last['zero_count'])} 个。",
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
        "、".join(f"{r['地区']}（{float(r['变化量']):+.2f}）" for _, r in top.iterrows()) + "。",
        f"- **变化幅度最小的地区**：{bottom['地区']}（{float(bottom['变化量']):+.2f}）。",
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
    "gdp_per_capita": "经济发展水平较高的地区通常拥有更强的产业基础、人才与资源条件，可能更有条件在政府工作中部署相关任务",
    "rd_intensity": "研发投入强度较高的地区更强调科技创新和产业升级，相关议题可能更容易进入科技和产业议程",
    "fiscal_per_capita": "财政能力较强的地区更有条件支持试点、项目和补贴，从而可能把相关议题写进具体任务",
}


def _mechanism_text(var, topic_name="该议题"):
    note = MECHANISM_NOTES.get(var)
    if not note:
        return None
    name = topic_name or "该议题"
    return f"围绕「{name}」：{note}"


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


def factor_conclusion(model_df, corr_df=None, topic_name="", fit_info=None):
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
                ci_txt = ""
                if "ci_lower" in terms.columns and "ci_upper" in terms.columns:
                    lo, hi = pd.to_numeric(r.get("ci_lower"), errors="coerce"), pd.to_numeric(r.get("ci_upper"), errors="coerce")
                    if pd.notna(lo) and pd.notna(hi):
                        ci_txt = f"，95%CI [{float(lo):.3f}, {float(hi):.3f}]"
                lines.append(f"- **{var_cn(r['term'])}**：系数 {sign}{coef:.3f}{ci_txt}，p={_p_text(r['p_value'])}，{sig_flag}。")
            if isinstance(fit_info, dict) and fit_info.get("n"):
                lines.append(f"- **样本信息**：N={fit_info.get('n')}，地区数 {fit_info.get('regions', '—')}，"
                             f"年份数 {fit_info.get('years', '—')}，因缺失剔除 {fit_info.get('dropped', '—')} 行；"
                             f"标准误：{fit_info.get('se_type', '—')}；R²={float(fit_info.get('r2', float('nan'))):.3f}，"
                             f"Adj. R²={float(fit_info.get('adj_r2', float('nan'))):.3f}。")
            if len(terms) >= 2:
                lines.append("- **多重比较提示**：同时检验多个变量时未做多重比较校正，个别 p<0.05 应结合系数大小与 95%CI 谨慎解读。")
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
            txt = _mechanism_text(v, topic_name)
            if txt:
                mech.append(f"- **{var_cn(v)}**：{txt}。")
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


def factor_brief(model_df, corr_df=None, fit_info=None):
    """概览页用的精简结论（3 条以内），详细解读放在折叠区。"""
    if (model_df is None or not len(model_df)) and (corr_df is None or not len(corr_df)):
        return ("尚未进行差异因素分析。请到“外部与关联”页导入外部数据并运行关联分析，"
                "这里会出现 2–3 条要点结论。")
    bullets = []
    if corr_df is not None and len(corr_df):
        parts = [f"{var_cn(r['variable'])}（{float(r['median_r']):+.2f}）"
                 for _, r in corr_df.iterrows() if pd.notna(r.get("median_r"))]
        if parts:
            bullets.append("- **分年度相关（中位 r）**：" + "、".join(parts[:4]) + "。")
    if model_df is not None and len(model_df):
        terms = model_df[
            ~model_df["term"].astype(str).str.startswith("C(") & (model_df["term"] != "Intercept")
        ].copy()
        terms["p_value"] = pd.to_numeric(terms["p_value"], errors="coerce")
        terms["coef"] = pd.to_numeric(terms["coef"], errors="coerce")
        sig = terms[terms["p_value"] < 0.05]
        if len(sig):
            bullets.append("- **回归显著项**：" + "、".join(
                f"{var_cn(r['term'])}（系数 {float(r['coef']):+.2f}，p={float(r['p_value']):.3f}）"
                for _, r in sig.iterrows()) + "（p<0.05）。")
        elif len(terms):
            bullets.append("- **回归**：控制地区与年份固定效应后，所选变量均不显著（p≥0.05）。")
    if isinstance(fit_info, dict) and fit_info.get("n"):
        bullets.append(f"- **样本**：N={fit_info.get('n')} 行、{fit_info.get('regions', '—')} 个地区、"
                       f"{fit_info.get('years', '—')} 年；标准误：{fit_info.get('se_type', '—')}。")
    bullets.append("- **边界**：统计关联不代表因果，只能作为线索；不能写成“导致/驱动”。")
    return "\n".join(bullets)


def pair_brief(pair):
    """两省对比的精简结论（概览页卡片用）。"""
    a, b = pair.get("province_a", ""), pair.get("province_b", "")
    la, lb = pair.get("a"), pair.get("b")
    if not la or not lb:
        return "所选省份数据不足。"
    latest = pair.get("latest_year", "")
    higher = pair.get("higher", "")
    gap = pair.get("gap", 0.0)
    lines = [
        f"- **{latest} 年最新密度**：{a} {_d2(la['latest'])}，{b} {_d2(lb['latest'])}；"
        f"差距 {gap:.2f}，{higher} 更高。",
        f"- **期间变化**：{a} {_d2(la['first_value'])} → {_d2(la['latest'])}（峰值 {la['peak_year']} 年 {_d2(la['peak_value'])}）；"
        f"{b} {_d2(lb['first_value'])} → {_d2(lb['latest'])}（峰值 {lb['peak_year']} 年 {_d2(lb['peak_value'])}）。",
    ]
    fma, fmb = la.get("first_mention"), lb.get("first_mention")
    if fma or fmb:
        lines.append(f"- **首次提及**：{a} {fma if fma else '—'} 年 ｜ {b} {fmb if fmb else '—'} 年。")
    lines.append("- **边界**：两省对比仅为描述与线索，具体原因需结合原文、政策文件与案例材料验证。")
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


def pair_conclusion(pair, rdata, model_df, main_vars, corr_df=None, evidence=None, topic_name=""):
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
        f"- **最新年份（{latest} 年）**：{a} 每万字密度 **{_d2(la['latest'])}**，{b} **{_d2(lb['latest'])}**；"
        f"差距 **{gap_end:.2f}**{ratio_txt}，{higher} 的重视程度更高。",
        f"- **差距变化**：两省差距从起始年的 {gap_start:.2f} 变为最新年的 {gap_end:.2f}，{gap_trend}。",
        f"- **首次提及**：{fm_txt}。",
        f"- **各自最高年份**：{a} 在 {la['peak_year']} 年最高（{_d2(la['peak_value'])}），"
        f"{b} 在 {lb['peak_year']} 年最高（{_d2(lb['peak_value'])}）。",
        f"- **期间均值（{rdata['first_year']}—{rdata['latest_year']}）**：{a} {_d2(la['mean'])}，{b} {_d2(lb['mean'])}。",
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
                ci_txt = ""
                if "ci_lower" in m.index and "ci_upper" in m.index:
                    lo, hi = pd.to_numeric(m.get("ci_lower"), errors="coerce"), pd.to_numeric(m.get("ci_upper"), errors="coerce")
                    if pd.notna(lo) and pd.notna(hi):
                        ci_txt = f"，95%CI [{float(lo):.3f}, {float(hi):.3f}]"
                seg.append(f"控制地区和年份差异后回归系数 {sign}{float(coef):.3f}{ci_txt}（p={float(pv):.3f}，{flag}）")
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
    mech = [f"- **{var_cn(v)}**：{_mechanism_text(v, topic_name)}。"
            for v in main_vars if _mechanism_text(v, topic_name)]
    if mech:
        lines += mech
        lines.append(f"- **说明**：资源条件可能通过“产业基础与人才 → 政策议程重视 → 具体项目与试点 → 文本中对「{topic_name or '该议题'}」的表述增加”这一链条影响注意力；"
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


SHORT_STEP_LABELS = {
    "ingest_and_validate_corpus": "语料检查",
    "build_attention_dataset": "文本测量",
    "merge_external_panel": "外部数据",
    "run_descriptive_analysis": "描述统计",
    "run_preregistered_models": "差异分析",
    "run_robustness_checks": "稳健性检查",
    "export_research_package": "导出研究包",
}


def _factor_clues(model_tbl, corr):
    """从相关/回归结果中提取简短的原因线索（仅统计关联）。"""
    parts = []
    if corr is not None and len(corr):
        for _, r in corr.iterrows():
            if pd.notna(r.get("median_r")):
                rr = float(r["median_r"])
                if abs(rr) >= 0.3:
                    parts.append(f"{var_cn(r['variable'])}{'正' if rr > 0 else '负'}相关（中位 r={rr:+.2f}）")
    if model_tbl is not None and len(model_tbl):
        terms = model_tbl[
            ~model_tbl["term"].astype(str).str.startswith("C(") & (model_tbl["term"] != "Intercept")
        ].copy()
        terms["p_value"] = pd.to_numeric(terms["p_value"], errors="coerce")
        terms["coef"] = pd.to_numeric(terms["coef"], errors="coerce")
        sig = terms[terms["p_value"] < 0.05]
        for _, r in sig.iterrows():
            parts.append(f"{var_cn(r['term'])}（回归系数 {float(r['coef']):+.2f}，p={float(r['p_value']):.3f}）")
    return parts


def time_trend_reason(year_stats, corr=None, model_tbl=None):
    ys = year_stats.sort_values("year")
    first, last = ys.iloc[0], ys.iloc[-1]
    delta = float(last["mean"]) - float(first["mean"])
    if delta > 0.05:
        why = "均值上升通常与议题在中央议程中升温、地方对标跟进有关"
    elif delta < -0.05:
        why = "均值回落可能反映议题热度从高位回归或报告表述口径变化"
    else:
        why = "均值总体平稳，说明议题在报告中的相对位置没有明显变化"
    clues = _factor_clues(model_tbl, corr)
    if clues:
        tail = "与已纳入外部变量的关系：" + "；".join(clues[:3]) + "（仅统计关联线索，不代表因果）。"
    else:
        tail = "若需检验原因，可在“外部与关联”中纳入人均 GDP、研发强度等变量做相关与回归；在此之前只能视为待检验的推测。"
    return f"- **可能原因**：{why}；{tail}"


def time_dispersion_reason(year_stats):
    ys = year_stats.sort_values("year")
    f, l = ys.iloc[0], ys.iloc[-1]
    iqr_f = float(f.get("q75", 0) - f.get("q25", 0)) if pd.notna(f.get("q75")) else 0.0
    iqr_l = float(l.get("q75", 0) - l.get("q25", 0)) if pd.notna(l.get("q75")) else 0.0
    if iqr_f > 0 and iqr_l > iqr_f * 1.15:
        spread = "省际分布呈扩大态势"
    elif iqr_f > 0 and iqr_l < iqr_f * 0.85:
        spread = "省际差距有所收敛"
    else:
        spread = "省际差距总体稳定"
    return ("- **可能原因**：" + spread + "。分化通常与地区经济财政基础、产业与创新禀赋、试点身份以及政策学习扩散的快慢有关；"
            "应结合“差异因素”与案例材料判断，不能仅凭箱线图下因果结论。")


def change_reason(prov_summary):
    if prov_summary is None or not len(prov_summary):
        return ""
    ps = prov_summary.sort_values("变化量", ascending=False)
    top, bottom = ps.iloc[0], ps.iloc[-1]
    return (f"- **可能原因**：{top['地区']}增幅最大（{float(top['变化量']):+.2f}），{bottom['地区']}变化最小"
            f"（{float(bottom['变化量']):+.2f}）。增幅差异可能来自产业与创新资源基础、政策试点身份、"
            "此前议题积累以及邻近省份的竞争压力；变化量只是首尾两年之差，不能当作趋势检验或因果证据。")


def space_rank_reason(panel, year, main_vars, corr=None, model_tbl=None):
    ly = panel[panel["year"] == year].sort_values("topic_per_10k", ascending=False)
    if len(ly) < 4 or not main_vars:
        clue = "；".join(_factor_clues(model_tbl, corr)[:2])
        base = "领先与靠后地区通常对应经济财政资源、产业基础、创新投入、试点身份与邻近竞争等差异"
        tail = ("；已纳入的外部变量中，" + clue + "（统计关联线索）") if clue else "；可在“外部与关联”导入外部数据后检验这些条件"
        return f"- **可能原因**：{base}{tail}。以上为待检验解释，不代表因果。"
    top, bot = ly.head(3), ly.tail(3)
    bits = []
    for v in main_vars[:2]:
        if v in ly.columns:
            tv = pd.to_numeric(top[v], errors="coerce").mean()
            bv = pd.to_numeric(bot[v], errors="coerce").mean()
            if pd.notna(tv) and pd.notna(bv):
                cmp = "领先三省更高" if tv > bv else ("领先三省更低" if tv < bv else "两者相当")
                bits.append(f"{var_cn(v)}均值领先三省 {fmt_num(tv)} vs 靠后三省 {fmt_num(bv)}（{cmp}）")
    if not bits:
        return ("- **可能原因**：暂无可比的外部条件数据；领先与靠后地区通常对应经济财政资源、产业基础、"
                "创新投入与试点布局差异，可在“外部与关联”导入数据后检验（待检验）。")
    return ("- **可能原因（同向线索）**：" + "；".join(bits) + "。资源与创新条件更好的地区通常更有能力把议题纳入议程并配套资源，"
            "但这是统计上的同向线索，不是因果结论；还需考虑试点身份、领导偏好与上级部署等未纳入因素。")


def space_block_reason(block_stats, year):
    if block_stats is None or not len(block_stats):
        return ""
    bl = block_stats[(block_stats["year"] == year) & block_stats["区域板块"].isin(["东部", "中部", "西部", "东北"])] \
        .sort_values("mean", ascending=False)
    if len(bl) < 2:
        return ""
    return (f"- **可能原因**：{bl.iloc[0]['区域板块']}整体领先、{bl.iloc[-1]['区域板块']}相对靠后，通常与区域经济发展水平、"
            "产业与创新资源分布以及国家级试点布局有关；但板块内部差异可能很大，不宜以板块一概而论（待检验）。")


def space_heat_reason(panel):
    means = panel.groupby("region")["topic_per_10k"].mean().sort_values(ascending=False)
    top_txt = "、".join(str(x) for x in means.head(3).index)
    bot_txt = "、".join(str(x) for x in means.tail(2).index)
    return (f"- **可能原因**：多年均值靠前的 {top_txt} 在多数年份保持较高关注，显示注意力具有连续性（政策惯性与既有产业基础）；"
            f"{bot_txt} 长期偏低，可能受资源条件与起步较晚影响。颜色深浅仅表示密度相对高低，不等于政策绩效。")


def scatter_reason(panel, year, var):
    sub = panel[panel["year"] == year][[var, "topic_per_10k"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 3 or sub[var].nunique() < 2 or sub["topic_per_10k"].nunique() < 2:
        return ""
    r = float(sub[var].corr(sub["topic_per_10k"]))
    if r > 0.1:
        dirn, phrase = "正相关", "条件更高的省区注意力也更高"
    elif r < -0.1:
        dirn, phrase = "负相关", "条件更高的省区注意力反而更低"
    else:
        dirn, phrase = "接近零相关", "两者没有明显同向关系"
    return (f"- **可能原因线索**：{year} 年{var_cn(var)}与密度的皮尔逊相关 r={r:+.2f}（{dirn}，n={len(sub)}），"
            f"即{phrase}。图上趋势线只是同年横截面拟合：相关不等于因果，仍需控制地区与年份差异并结合案例判断。")


def pair_trend_reason(pair):
    a, b = pair.get("province_a", ""), pair.get("province_b", "")
    la, lb = pair.get("a") or {}, pair.get("b") or {}
    fma, fmb = la.get("first_mention"), lb.get("first_mention")
    seg = []
    if fma and fmb and fma != fmb:
        early, late = (a, b) if fma < fmb else (b, a)
        seg.append(f"{early} 比 {late} 早 {abs(int(fma) - int(fmb))} 年首次提及关键词")
    elif fma or fmb:
        only, yr = (a, fma) if fma else (b, fmb)
        seg.append(f"仅 {only} 在 {yr} 年及以后出现命中，另一省尚未进入议程")
    if not seg:
        return ""
    return ("- **可能原因**：" + seg[0] + "；起步早晚与两省资源条件、产业基础、试点身份及邻近示范压力有关，"
            "起步更早的省份通常有更多时间把表述转化为具体项目，但需结合外部因素趋势与原文证据进一步核实（待检验）。")


def pair_scatter_reason(panel, latest_year, var, a, b):
    if not var or var not in panel.columns:
        return ""
    ly = panel[panel["year"] == latest_year].copy()
    ly["_v"] = pd.to_numeric(ly[var], errors="coerce")
    ly = ly.dropna(subset=["_v"])
    if not len(ly) or ly["_v"].nunique() < 2:
        return ""
    ly["_rank"] = ly["_v"].rank(ascending=False, method="min").astype(int)
    n = len(ly)
    seg = []
    for prov in (a, b):
        row = ly[ly["region"] == prov]
        if len(row):
            seg.append(f"{prov} 的{var_cn(var)}为 {fmt_num(row.iloc[0]['_v'])}"
                       f"（全国第 {int(row.iloc[0]['_rank'])}/{n}）")
    if not seg:
        return ""
    return ("- **可能原因线索**：" + "，".join(seg) + "。散点展示的是同年横截面关系：若资源条件更高的一方注意力也更高，"
            "可作为方向一致的候选解释；但点位离散、样本有限且未控制其他因素，不能据此认定因果。")


def pair_factor_trend_reason(panel, var, a, b, first_year, latest_year):
    if not var or var not in panel.columns:
        return ""
    def _ends(prov):
        g = panel[panel["region"] == prov].sort_values("year")
        s = pd.to_numeric(g[var], errors="coerce").dropna()
        return (float(s.iloc[0]), float(s.iloc[-1])) if len(s) >= 2 else (None, None)
    a0, a1 = _ends(a)
    b0, b1 = _ends(b)
    if None in (a0, a1, b0, b1):
        return ""
    return (f"- **可能原因线索**：{first_year}—{latest_year} 年{a}的{var_cn(var)}从 {fmt_num(a0)} 变为 {fmt_num(a1)}，"
            f"{b}从 {fmt_num(b0)} 变为 {fmt_num(b1)}。两省资源条件的差距若与其注意力差距同向，可作为候选解释；"
            "但资源变化与注意力变化谁先谁后，需另行检验。")


def _goto_callback(page_key, page):
    """按钮回调：在下一轮脚本运行、widget 创建之前切换项目页面。"""
    st.session_state["_goto"] = {"key": page_key, "page": page}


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

    step_states = run_state.step_states(protocol, WORK_ROOT)
    stale_steps = [s for s in STEP_ORDER if step_states.get(s, {}).get("stale")]
    next_step = next((s for s in STEP_ORDER
                      if step_states.get(s, {}).get("state") in ("not_run", "stale", "error")), None)

    page_key = f"workspace_page_{project_key}"
    default_page = "研究概览" if (doc_metrics is not None and len(doc_metrics)) else "数据生产"
    # 页面状态显式写入 session_state 后再创建 pills：切换项目、执行按钮后都不会被重置回首页
    cur_page = st.session_state.get(page_key)
    if cur_page in OLD_PAGE_MAP:  # 兼容旧版 7 页面的会话状态
        cur_page = OLD_PAGE_MAP[cur_page]
    if cur_page not in PAGE_OPTIONS:
        cur_page = default_page
    st.session_state[page_key] = cur_page
    pending_goto = st.session_state.pop("_goto", None)
    if isinstance(pending_goto, dict) and pending_goto.get("key") == page_key \
            and pending_goto.get("page") in PAGE_OPTIONS:
        st.session_state[page_key] = pending_goto["page"]
    wpage = st.pills("项目页面", PAGE_OPTIONS, selection_mode="single", key=page_key)
    if wpage not in PAGE_OPTIONS:
        wpage = default_page

    if stale_steps:
        detail = "；".join(f"{SHORT_STEP_LABELS.get(s, s)}（{step_states[s]['reason']}）" for s in stale_steps)
        st.warning("以下步骤的结果已过期，当前页面与导出仍基于旧版本，请重新运行：" + detail + "。")

    # ================= 研究概览 =================
    if wpage == "研究概览":
        rdata = reporting.prepare_report_data(protocol, WORK_ROOT)
        if rdata.get("stale_note"):
            st.warning(rdata["stale_note"])
        if not rdata["ready"]:
            st.info("还没有可展示的地区—年份结果。按步骤完成数据生产后，这里会自动生成概览与结论。")
            if next_step:
                st.button(f"开始：{STEP_LABELS.get(next_step, next_step)} →",
                          key=f"btn_go_next_empty_{project_key}", type="primary",
                          on_click=_goto_callback, args=(page_key, PAGE_FOR_STEP[next_step]))
            if doc_metrics is not None and len(doc_metrics):
                st.subheader("文档级概览（暂无地区—年份标签时）")
                dm = doc_metrics.copy()
                dm["_v"] = pd.to_numeric(dm.get("topic_per_10k"), errors="coerce")
                m1, m2, m3 = st.columns(3)
                m1.metric("文档数", len(dm))
                m2.metric("每万字密度均值", _d2(dm['_v'].mean()) if dm["_v"].notna().any() else "—")
                m3.metric("零命中文档", int((pd.to_numeric(dm.get("keyword_hits"), errors="coerce").fillna(0) == 0).sum()))
                show_cols = [c for c in ["doc_id", "region", "year", "keyword_hits", "effective_char_count",
                                         "topic_per_10k", "file_name"] if c in dm.columns]
                if show_cols:
                    st.dataframe(display_table(dm.sort_values("_v", ascending=False).head(30), show_cols),
                                 width="stretch", hide_index=True)
                st.caption("完整结果与静态图已保存在 outputs/ 目录，并会随研究包一起导出。给文档加上年份/地区标签后才会出现地区—年份页面。")
        else:
            topic_name = topic.get("name", "")
            panel = rdata["panel"]
            year_stats = rdata["year_stats"]
            prov_summary = rdata["province_summary"]
            block_stats = rdata["block_stats"]
            latest_year = rdata["latest_year"]
            first_year = rdata["first_year"]
            model_tbl = read_csv(OUTPUTS / "association_model.csv")
            corr = read_csv(OUTPUTS / "association_correlations.csv")
            try:
                fit_path = OUTPUTS / "association_fit.json"
                fit_info = json.loads(fit_path.read_text(encoding="utf-8")) if fit_path.exists() else None
            except Exception:
                fit_info = None
            ext_vars = rdata["ext_vars"]
            preferred = [v for v in ["gdp_per_capita", "rd_intensity", "fiscal_per_capita"] if v in ext_vars]
            main_vars = preferred if preferred else ext_vars[:4]

            st.caption(f"数据范围：{panel['region'].nunique()} 个地区，{first_year}—{latest_year} 年。以下各节按年份分开比较。")
            sections = ["时间差异", "空间格局", "差异因素", "两省对比"]
            sec = st.segmented_control("报告分区", sections, default=sections[0],
                                       key=f"result_section_{project_key}")
            if isinstance(sec, list):
                sec = sec[0] if sec else sections[0]
            if sec not in sections:
                sec = sections[0]

            # ---------- 时间差异：每张图下方给出原因简析 ----------
            if sec == sections[0]:
                st.subheader("时间差异")
                st.caption("看各年整体变化、每年省份差距，以及各省从起始年到最新年的变化幅度。")
                view1 = st.segmented_control("图表视图", ["年度趋势线", "年度分布箱线图", "各省首尾变化"],
                                             default="年度趋势线", key=f"trend_view_{project_key}")
                if view1 == "各省首尾变化":
                    if prov_summary is not None and len(prov_summary):
                        ps_sorted = prov_summary.sort_values("变化量", ascending=True).copy()
                        ps_sorted["_简称"] = ps_sorted["地区"].map(_short_region)
                        fig_change = px.bar(ps_sorted, x="变化量", y="_简称", orientation="h",
                                            labels={"变化量": "变化量（最新年 − 起始年，每万字）", "_简称": "地区"},
                                            title=f"各省首尾年份变化（{first_year} → {latest_year} 年）")
                        show_plot(fig_change, f"plot_change_{project_key}",
                                  height=max(460, 22 * len(ps_sorted) + 150))
                    note = (change_conclusion(prov_summary, first_year, latest_year) or "") + "\n" + change_reason(prov_summary)
                    render_result_card(note.strip(), "result_card_change", "原因简析")
                    with st.expander("查看分省汇总表（起始年、最新年、最高年、首次提及年）"):
                        st.dataframe(prov_summary, width="stretch", hide_index=True)
                elif view1 == "年度分布箱线图":
                    fig_box = px.box(panel, x="year", y="topic_per_10k", points="outliers",
                                     labels={"year": "年份", "topic_per_10k": "每万字密度"},
                                     title="各年度省份分布（箱线图）")
                    fig_box.update_xaxes(tickmode="array", tickvals=sorted(panel["year"].unique().tolist()))
                    show_plot(fig_box, f"plot_box_{project_key}", height=400)
                    note = (overall_conclusion(year_stats) or "") + "\n" + time_dispersion_reason(year_stats)
                    render_result_card(note.strip(), "result_card_overall", "原因简析")
                else:
                    fig = px.line(year_stats, x="year", y=["mean", "median"], markers=True,
                                  labels={"year": "年份", "value": "每万字密度", "variable": "指标"},
                                  title="各年度均值与中位数")
                    fig.for_each_trace(lambda tr: tr.update(name={"mean": "均值", "median": "中位数"}.get(tr.name, tr.name)))
                    fig.update_xaxes(tickmode="array", tickvals=sorted(year_stats["year"].tolist()))
                    fig.update_traces(line=dict(width=2.4), marker=dict(size=6))
                    fig.update_layout(legend_title_text="")
                    show_plot(fig, f"plot_trend_{project_key}", height=400)
                    note = (overall_conclusion(year_stats) or "") + "\n" + time_trend_reason(year_stats, corr, model_tbl)
                    render_result_card(note.strip(), "result_card_overall", "原因简析")
                    with st.expander("查看年度统计表"):
                        ys_show = year_stats.rename(columns={
                            "year": "年份", "n_regions": "省份数", "mean": "均值", "median": "中位数",
                            "q25": "下四分位数", "q75": "上四分位数", "min": "最小值", "max": "最大值",
                            "zero_count": "零命中省份数"})
                        st.dataframe(ys_show, width="stretch", hide_index=True)

            # ---------- 空间格局：强/弱地区与原因在每张图下方 ----------
            elif sec == sections[1]:
                st.subheader("空间格局")
                st.caption("选一个年份，比较同年各省和东部/中部/西部/东北的差别；只看同年内排名，不跨年合并。")
                years = sorted(panel["year"].unique().tolist(), reverse=True)
                y_sel = st.selectbox("选择年份", years, key=f"res_year_{project_key}")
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
                            fig_block.update_xaxes(tickmode="array", tickvals=sorted(bs["year"].unique().tolist()))
                            fig_block.update_traces(line=dict(width=2.2), marker=dict(size=5))
                            show_plot(fig_block, f"plot_block_{project_key}", height=400)
                    else:
                        st.info("没有可用的区域分组数据。")
                    render_result_card(space_block_reason(block_stats, y_sel), "result_card_block", "原因简析")
                elif view2 == "省×年热力图":
                    heat = panel.pivot_table(index="region", columns="year", values="topic_per_10k", aggfunc="first")
                    heat = heat.reindex(panel.groupby("region")["topic_per_10k"].mean().sort_values(ascending=False).index)
                    heat.index = [_short_region(r) for r in heat.index]
                    fig_heat = px.imshow(heat, aspect="auto",
                                         labels={"x": "年份", "y": "地区", "color": "每万字密度"},
                                         title="各省份逐年变化热力图", color_continuous_scale="YlOrRd")
                    fig_heat.update_xaxes(tickmode="array", tickvals=list(heat.columns),
                                          tickangle=0, side="top")
                    fig_heat.update_yaxes(tickfont=dict(size=10.5))
                    fig_heat.update_layout(
                        height=max(480, 21 * len(heat) + 150),
                        coloraxis_colorbar=dict(thickness=12, len=0.78, tickfont=dict(size=10),
                                                title=dict(text="密度", side="top")))
                    show_plot(fig_heat, f"plot_heat_{project_key}")
                    render_result_card(space_heat_reason(panel), "result_card_heat", "原因简析")
                else:
                    sub_plot = sub.copy()
                    sub_plot["_简称"] = sub_plot["region"].map(_short_region)
                    fig_rank = px.bar(sub_plot, x="topic_per_10k", y="_简称", orientation="h",
                                      labels={"topic_per_10k": "每万字密度", "_简称": "地区"},
                                      title=f"{y_sel} 年各地区排序（仅同年内比较）")
                    fig_rank.update_yaxes(automargin=True, tickfont=dict(size=11))
                    show_plot(fig_rank, f"plot_rank_{project_key}_{y_sel}",
                              height=max(460, 22 * len(sub) + 150))
                    note = (year_region_conclusion(panel, y_sel) or "") + "\n" + space_rank_reason(panel, y_sel, main_vars, corr, model_tbl)
                    render_result_card(note.strip(), "result_card_region", "原因简析")
                with st.expander(f"查看 {y_sel} 年全部地区数据"):
                    show = sub.sort_values("topic_per_10k", ascending=False).reset_index(drop=True)
                    show.insert(0, "排名", range(1, len(show) + 1))
                    show["区域板块"] = show["region"].map(reporting.region_block)
                    st.dataframe(show[["排名", "region", "区域板块", "topic_per_10k", "n_docs"]].rename(
                        columns={"region": "地区", "topic_per_10k": "每万字密度", "n_docs": "文档数"}),
                        width="stretch", hide_index=True)
                jc1, jc2 = st.columns([3, 1])
                pick_regs = sorted(panel["region"].dropna().unique().tolist())
                pick_reg = jc1.selectbox("跳转查看某地区的原文证据", pick_regs,
                                         key=f"jump_reg_{project_key}_{y_sel}")
                if jc2.button("查看原文证据", key=f"btn_jump_ev_{project_key}_{y_sel}"):
                    st.session_state["_pending_evidence"] = {"region": pick_reg, "year": int(y_sel)}
                    st.session_state["_goto"] = {"key": page_key, "page": "原文证据"}
                    st.rerun()

            # ---------- 差异因素 ----------
            elif sec == sections[2]:
                st.subheader("差异因素分析（相关、回归与因果边界）")
                st.caption("相关按年分别计算；回归控制地区与年份固定效应并按地区聚类稳健标准误。")
                if not ext_vars:
                    st.info("尚未导入外部数据。请到“外部与关联”页上传 GDP、财政、研发等表格并完成融合和分析。")
                else:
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
                            note = scatter_reason(panel, f_year, f_var) or "- 该年样本不足，暂无法给出图下解读。"
                        else:
                            note = "- 该年没有可用的外部变量观测。"
                        render_result_card(note, "result_card_factor_scatter", "原因简析")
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
                                fig_corr.update_yaxes(automargin=True)
                                show_plot(fig_corr, f"plot_corr_bar_{project_key}",
                                          height=max(320, 34 * len(c_plot) + 150))
                        render_result_card(factor_brief(model_tbl, corr, fit_info),
                                           "result_card_factors", "原因简析")
                    with st.expander("查看详细解读（相关性、回归设定、机制说明与因果边界）"):
                        st.markdown(factor_conclusion(model_tbl, corr, topic_name=topic_name, fit_info=fit_info))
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

            # ---------- 两省对比：图表下方给原因线索 ----------
            else:
                st.subheader("两省对比")
                st.caption("选两个省份，对比密度走势、外部条件、统计证据与原文依据（默认选中最新年最高与最低省份）。")
                regions = sorted(panel["region"].dropna().unique().tolist())
                lr2 = rdata["latest_rank"]
                top_default = lr2.iloc[0]["region"] if len(lr2) else regions[0]
                bottom_default = lr2.iloc[-1]["region"] if len(lr2) else regions[-1]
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
                    # 双栏对照磁贴
                    la, lb = pair.get("a"), pair.get("b")
                    if la and lb:
                        ca, cb = st.columns(2)
                        for col, prov, dd in [(ca, a, la), (cb, b, lb)]:
                            with col:
                                with st.container(border=True):
                                    st.markdown(f"**{prov}**")
                                    x1, x2, x3 = st.columns(3)
                                    x1.metric("最新密度", _d2(dd["latest"]), help=f"{latest_year} 年每万字密度")
                                    x2.metric("峰值年份", f"{dd['peak_year']}", help=f"峰值 {_d2(dd['peak_value'])}")
                                    x3.metric("期间均值", _d2(dd["mean"]))
                                    fm_txt = f"{dd['first_mention']} 年" if dd.get("first_mention") else "未提及"
                                    st.caption(f"首次提及：{fm_txt}")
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
                        note = (pair_scatter_reason(panel, latest_year, pair_factor, a, b) or "") + "\n" + pair_brief(pair)
                    elif view5 == "外部因素趋势" and main_vars:
                        ft = build_trend_frame(panel, [a, b], var=pair_factor)
                        fig_ft = px.line(ft, x="年份", y="数值", color="系列", markers=True,
                                         labels={"数值": var_cn(pair_factor), "系列": "地区"},
                                         title=f"{a} 与 {b} 的{var_cn(pair_factor)}变化")
                        fig_ft.update_xaxes(tickmode="array",
                                            tickvals=sorted(ft["年份"].unique().tolist()))
                        fig_ft.update_traces(line=dict(width=2.2), marker=dict(size=5))
                        show_plot(fig_ft, f"plot_pair_factor_{project_key}", height=400)
                        note = (pair_factor_trend_reason(panel, pair_factor, a, b, first_year, latest_year)
                                or "") + "\n" + pair_brief(pair)
                    else:
                        trend_df = build_trend_frame(panel, [a, b])
                        fig_pt = px.line(trend_df, x="年份", y="数值", color="系列", markers=True,
                                         labels={"数值": "每万字密度", "系列": "地区"},
                                         title=f"{a} 与 {b} 的年度变化（同图给出全部省份均值）")
                        fig_pt.update_xaxes(tickmode="array",
                                            tickvals=sorted(trend_df["年份"].unique().tolist()))
                        fig_pt.update_traces(line=dict(width=2.2), marker=dict(size=5))
                        show_plot(fig_pt, f"plot_pair_trend_{project_key}", height=400)
                        note = pair_brief(pair) + "\n" + pair_trend_reason(pair)
                    render_result_card(note.strip(), "result_card_pair", "原因简析")
                    with st.expander("查看完整对比解读（形成过程、外部条件、统计证据、机制与原文依据）"):
                        st.markdown(pair_conclusion(pair, rdata, model_tbl, main_vars, corr_df=corr,
                                                    evidence=evidence, topic_name=topic_name))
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

    # ================= 数据生产（步骤 1 语料检查 + 步骤 2 文本测量） =================
    if wpage == "数据生产":
        st1_state = step_states.get("ingest_and_validate_corpus", {}).get("state", "not_run")
        section_header("步骤 1 · 语料检查", st1_state,
                       "扫描、解析、去重与异常检查；缺失登记不填 0，中央/上级文本单列。")
        if st.button("运行语料检查" if st1_state in ("not_run", "stale", "error") else "重新运行语料检查",
                     type="primary", key="btn_ingest"):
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
            c2.metric("纳入分析", n_included, help="有效且通过质量检查的文档，含中央/上级单列文本")
            c3.metric("中央/上级单列", n_central, help="如国务院文本：单独保存，不进入地区面板与回归")
            manual = read_csv(OUTPUTS / "manual_review.csv")
            if manual is not None and len(manual):
                st.warning(f"有 {len(manual)} 条记录需要处理，可在下方清单中查看原因。")
            with st.expander(f"查看语料清单（{len(manifest)} 行）"):
                st.dataframe(display_table(manifest, ["doc_id", "region", "year", "file_name",
                                                      "effective_char_count", "include_status", "issue_message"]),
                             width="stretch", height=300, hide_index=True)
                if manual is not None and len(manual):
                    st.markdown(f"**需处理记录（{len(manual)} 条）**")
                    st.dataframe(display_table(manual, ["doc_id", "region", "year", "file_name",
                                                         "include_status", "issue_type", "issue_message"]),
                                 width="stretch", hide_index=True)
        else:
            st.caption("尚未检查语料。点击上方按钮开始步骤 1。")
        report = read_text(OUTPUTS / "data_quality_report.md")
        if report:
            with st.expander("查看完整质量报告"):
                st.markdown(report)

    # ================= 文本测量 =================
    if wpage == "数据生产":
        st.divider()
        st2_state = step_states.get("build_attention_dataset", {}).get("state", "not_run")
        section_header("步骤 2 · 文本测量", st2_state,
                       "词典法：每万字密度 = 关键词命中次数 ÷ 有效正文字数 × 10000；最长匹配、不重复计数、全半角与大小写归一。")
        if st.button("运行文本测量" if st2_state in ("not_run", "stale", "error") else "重新运行文本测量",
                     type="primary", key="btn_metrics"):
            with st.spinner("正在计算…"):
                res = agent.run_step("build_attention_dataset")
            show_step_result(res)
            doc_metrics = read_csv(PROCESSED / "doc_metrics.csv")
            evidence = read_csv(PROCESSED / "topic_evidence.csv")
        if doc_metrics is not None and len(doc_metrics):
            dm = doc_metrics.copy()
            dm["_v"] = pd.to_numeric(dm.get("topic_per_10k"), errors="coerce")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("文档数", len(dm))
            m2.metric("每万字密度均值", _d2(dm["_v"].mean()) if dm["_v"].notna().any() else "—")
            m3.metric("零命中文档", int((pd.to_numeric(dm.get("keyword_hits"), errors="coerce").fillna(0) == 0).sum()),
                      help="有效文本但未命中任何关键词的文档；与缺失区分")
            m4.metric("关键词数", len(protocol.get("keywords") or []), help="当前协议中的关键词数量")
            st.caption("有效字数只统计汉字、字母和数字；关键词按最长匹配、不重复计数。")
            st.download_button("下载文本测量数据（CSV）", doc_metrics.to_csv(index=False).encode("utf-8-sig"),
                               file_name="doc_metrics.csv")
            with st.expander(f"查看每篇文本的测量结果（{len(doc_metrics)} 行）"):
                st.dataframe(display_table(doc_metrics, ["doc_id", "region", "year", "sample_group",
                                                          "keyword_hits", "effective_char_count",
                                                          "topic_per_10k", "mentioned", "topic_sentence_share"]),
                             width="stretch", height=300, hide_index=True)
            ry_show = read_csv(PROCESSED / "region_year_metrics.csv")
            if ry_show is not None and len(ry_show):
                with st.expander(f"地区—年份数据（{len(ry_show)} 行）"):
                    st.dataframe(display_table(ry_show), width="stretch", hide_index=True)
            if evidence is not None and len(evidence):
                with st.expander(f"关键词原文证据（{len(evidence)} 行，此处显示前 200 行）"):
                    st.dataframe(display_table(evidence.head(200), ["doc_id", "region", "year", "keyword",
                                                                     "hit_count", "file_name", "evidence_sentences"]),
                                 width="stretch", hide_index=True)

            # ---------- 测量验证：人工金标准（可选） ----------
            with st.expander("测量验证（人工金标准）：抽查标注并计算 Kappa / F1"):
                st.caption("分层抽取文档生成标注表 → 人工判断每篇是否讨论本议题（human_is_topic 填 1 或 0）"
                           "→ 上传后计算与关键词法 mentioned 的精确率、召回率、F1 和 Cohen's Kappa。")
                if st.button("生成验证样本（CSV）", key="btn_val_sample"):
                    rv = validation.build_validation_sample(protocol, WORK_ROOT, n_docs=30)
                    if rv.get("status") == "error":
                        st.error("；".join(rv.get("errors") or ["生成失败"]))
                    else:
                        st.success(f"已生成 {rv['counts']['sampled_docs']} 篇分层样本（命中/未命中约各半），请下载标注后上传。")
                sample_path = OUTPUTS / "validation_sample.csv"
                if sample_path.exists():
                    st.download_button("下载验证样本（CSV）", sample_path.read_bytes(),
                                       file_name="validation_sample.csv", key="dl_val_sample")
                val_up = st.file_uploader("上传已标注的验证样本（CSV，human_is_topic 列填 1/0）",
                                          type=["csv"], key="val_uploader")
                if val_up is not None:
                    try:
                        vdf = pd.read_csv(io.BytesIO(val_up.getvalue()))
                        rv = validation.evaluate_validation(protocol, WORK_ROOT, df=vdf)
                        if rv.get("status") == "error":
                            st.error("；".join(rv.get("errors") or ["评估失败"]))
                        else:
                            c = rv.get("counts", {})
                            v1, v2, v3, v4 = st.columns(4)
                            v1.metric("Cohen's Kappa", "—" if c.get("kappa") is None else f"{c['kappa']:.3f}")
                            v2.metric("F1", "—" if c.get("f1") is None else f"{c['f1']:.3f}")
                            v3.metric("精确率", "—" if c.get("precision") is None else f"{c['precision']:.3f}")
                            v4.metric("召回率", "—" if c.get("recall") is None else f"{c['recall']:.3f}")
                            if rv.get("warnings"):
                                st.warning("；".join(rv["warnings"]))
                            else:
                                st.success("验证报告已生成并保存，随研究包导出。")
                    except Exception as e:
                        st.error(f"读取或评估失败：{e}")
                val_report = read_text(OUTPUTS / "validation_report.md")
                if val_report:
                    with st.expander("查看测量验证报告"):
                        st.markdown(val_report)
        else:
            st.caption("尚未生成测量结果，请先完成步骤 1 语料检查。")

    # ================= 外部与关联（步骤 3 外部数据 + 步骤 4 差异分析 + 步骤 5 稳健性） =================
    if wpage == "外部与关联":
        st3_state = step_states.get("merge_external_panel", {}).get("state", "not_run")
        section_header("步骤 3 · 外部数据", st3_state,
                       "导入 GDP、财政、研发等地区—年份数据（需含 province/region 与 year 列），按地区—年份融合到测量面板；缺失不插值、不填 0。")
        ext_dir = WORK_ROOT / protocol["external_data"]["dir"]
        ext_files = sorted([p.name for p in ext_dir.glob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls")]) if ext_dir.is_dir() else []
        st.caption("已导入文件：" + ("、".join(ext_files) if ext_files else "无"))
        if ext_files:
            with st.expander("管理已导入的外部数据文件"):
                del_name = st.selectbox("选择文件", ext_files, key=f"ext_del_sel_{project_key}")
                del_ok = st.checkbox("确认删除该外部数据文件（删除后需重新融合）", key=f"ext_del_ok_{project_key}")
                if st.button("删除所选文件", key=f"ext_del_btn_{project_key}", disabled=not del_ok):
                    try:
                        (ext_dir / del_name).unlink()
                        st.success(f"已删除 {del_name}，请重新运行融合。")
                        st.rerun()
                    except Exception as e:
                        st.error(f"删除失败：{e}")
        up = st.file_uploader("上传表格文件（CSV 或 XLSX）", type=["csv", "xlsx"], accept_multiple_files=True,
                              key="ext_uploader")
        st.caption(f"单次最多 {MAX_UPLOAD_FILES} 个文件、单文件不超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB。")
        b1, b2 = st.columns([1, 1])
        can_merge = bool(up) or bool(ext_files)
        if not up and not ext_files:
            st.caption("先上传外部数据表，或使用内置省域统计数据。")
        save_label = "保存并融合" if up else ("重新融合已有数据" if ext_files else "保存并融合")
        if b1.button(save_label, type="primary", key="btn_save_ext", disabled=not can_merge):
            invalid = False
            if up and len(up) > MAX_UPLOAD_FILES:
                st.error(f"文件过多（{len(up)} 个），单次最多 {MAX_UPLOAD_FILES} 个。")
                invalid = True
            elif up and any(len(f.getvalue()) > MAX_UPLOAD_BYTES for f in up):
                st.error(f"存在超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 的文件，请拆分后再上传。")
                invalid = True
            if not invalid:
                if up:
                    ext_dir.mkdir(parents=True, exist_ok=True)
                    for f in up:
                        (ext_dir / Path(f.name).name).write_bytes(f.getvalue())
                with st.spinner("正在融合…"):
                    res = agent.run_step("merge_external_panel")
                msg = (f"已保存 {len(up)} 个文件并完成融合" if up else "已重新融合") + \
                      f"（状态：{STATUS_CN.get(res.get('status'), res.get('status'))}）。"
                if res.get("warnings"):
                    msg += "；" + "；".join(res["warnings"])
                st.session_state["_flash_success"] = msg
                st.rerun()
        if b2.button("使用内置省域统计数据并融合", key="btn_builtin_stats"):
            try:
                resources.copy_stats_to_project(APP_ROOT, protocol, dest_root=WORK_ROOT)
                with st.spinner("正在融合…"):
                    res = agent.run_step("merge_external_panel")
                st.session_state["_flash_success"] = (
                    f"已复制内置省域统计并完成融合（状态：{STATUS_CN.get(res.get('status'), res.get('status'))}）。")
                st.rerun()
            except Exception as e:
                st.error(f"复制或融合失败：{e}")
        if ready is not None and len(ready):
            with st.expander(f"查看融合结果预览（{len(ready)} 行）"):
                show_cols = [c for c in ready.columns if c not in ("protocol_version", "doc_sha256")]
                st.dataframe(display_table(ready.head(200), show_cols), width="stretch", hide_index=True)
            st.download_button("下载融合后的数据（CSV）", ready.to_csv(index=False).encode("utf-8-sig"),
                               file_name="analysis_ready_panel.csv")
        ext_report = read_text(OUTPUTS / "external_merge_report.md")
        if ext_report:
            with st.expander("查看外部数据融合报告"):
                st.markdown(ext_report)

    # ================= 差异分析（接步骤 3 下方） =================
    if wpage == "外部与关联":
        st.divider()
        st4_state = step_states.get("run_preregistered_models", {}).get("state", "not_run")
        section_header("步骤 4 · 差异分析", st4_state,
                       "分年度相关（每年单独计算）+ 面板回归（控制地区与年份固定效应，按地区聚类稳健标准误）；结果只作统计关联，不代表因果。")
        if ready is None or not len(ready):
            st.info("请先完成上方步骤 3：导入或复制外部数据并完成融合。")
        else:
            candidates = [c for c in ready.columns
                          if c not in generic_flow.METRIC_EXCLUDE and not str(c).endswith("_dup")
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
            if st.button("开始分析" if st4_state in ("not_run", "stale", "error") else "重新分析",
                         type="primary", key="btn_assoc"):
                saved_file.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
                with st.spinner("正在计算…"):
                    res = agent.run_step("run_preregistered_models")
                show_step_result(res)
            model_tbl = read_csv(OUTPUTS / "association_model.csv")
            corr = read_csv(OUTPUTS / "association_correlations.csv")
            try:
                fit_path = OUTPUTS / "association_fit.json"
                fit_info = json.loads(fit_path.read_text(encoding="utf-8")) if fit_path.exists() else None
            except Exception:
                fit_info = None
            render_result_card(factor_brief(model_tbl, corr, fit_info), "result_card_factors_detail", "本节结论")
            with st.expander("查看详细解读（方法设定、机制说明与因果边界）"):
                st.markdown(factor_conclusion(model_tbl, corr, topic_name=topic.get("name", ""), fit_info=fit_info))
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
                with st.expander("查看回归结果明细（含 95% CI）"):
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
                        header = (f"> 以下内容由 DeepSeek（{model}）生成，仅供起草参考，需研究者核对。\n"
                                  f"> 生成时协议版本：{protocol.get('protocol_version', '')}。"
                                  "如后续修改关键词或重跑分析，此草稿可能过期，请重新生成。\n\n")
                        (OUTPUTS / "ai_interpretation.md").write_text(header + content, encoding="utf-8")
                        st.success("已生成并保存。")
                    except Exception as e:
                        st.error(f"生成失败：{e}")
            else:
                st.caption("配置智能层后，可让 DeepSeek 在此生成解读草稿（可选）。")
            ai_text = read_text(OUTPUTS / "ai_interpretation.md")
            if ai_text:
                with st.expander("查看 AI 解读草稿（仅供起稿参考，需人工核对）"):
                    st.markdown(ai_text)

        st.divider()
        st5_state = step_states.get("run_robustness_checks", {}).get("state", "not_run")
        section_header("步骤 5 · 稳健性检查", st5_state,
                       "替代指标（议题句占比 / 原始字符分母 / 提及文档占比）、留一关键词、替代词典与报告长度诊断。")
        if st.button("运行稳健性检查" if st5_state in ("not_run", "stale", "error") else "重新运行稳健性检查",
                     key="btn_robustness"):
            with st.spinner("正在计算稳健性指标…"):
                res = agent.run_step("run_robustness_checks")
            show_step_result(res)
        robust_report = read_text(OUTPUTS / "robustness_report.md")
        if robust_report:
            with st.expander("查看稳健性报告"):
                st.markdown(robust_report)

    # ================= 原文证据 =================
    if wpage == "原文证据":
        st.button("← 返回研究概览", key=f"btn_back_overview_{project_key}",
                  on_click=_goto_callback, args=(page_key, "研究概览"))
        section_header("原文证据", None, "查看指标背后的原文句子和计算过程。")
        if evidence is None or not len(evidence):
            st.info("尚无原文证据。请先完成语料检查和文本测量。")
        else:
            ev = evidence.copy()
            if "region" not in ev.columns:
                ev["region"] = ""
            ev["region_label"] = ev["region"].fillna("").astype(str).str.strip().replace("", "未标注")
            ev["year_label"] = ev["year"].apply(year_label) if "year" in ev.columns else "未标注"
            # 支持从“研究结果”页带筛选条件跳转过来
            pending = st.session_state.pop("_pending_evidence", None)
            kw_options = ["全部"] + sorted(ev["keyword"].dropna().astype(str).unique().tolist())
            reg_options = ["全部"] + sorted(ev["region_label"].unique().tolist())
            all_years = ["全部"] + sorted(ev["year_label"].unique().tolist())
            for key_, opts in (("ev_kw", kw_options), ("ev_region", reg_options), ("ev_year", all_years)):
                if st.session_state.get(key_) not in opts:
                    st.session_state.pop(key_, None)
            if pending:
                if pending.get("region") in reg_options:
                    st.session_state["ev_region"] = pending["region"]
                pv = pending.get("year")
                if pv is not None and str(pv) in all_years:
                    st.session_state["ev_year"] = str(pv)
            c1, c2, c3 = st.columns(3)
            kw = c1.selectbox("关键词", kw_options, key="ev_kw")
            reg = c2.selectbox("地区", reg_options, key="ev_region")
            sub = ev.copy()
            if kw != "全部":
                sub = sub[sub["keyword"] == kw]
            if reg != "全部":
                sub = sub[sub["region_label"] == reg]
            yr_options = ["全部"] + sorted(sub["year_label"].unique().tolist())
            if st.session_state.get("ev_year") not in yr_options:
                st.session_state.pop("ev_year", None)
            yr = c3.selectbox("年份", yr_options, key="ev_year")
            if yr != "全部":
                sub = sub[sub["year_label"] == yr]
            if not len(sub):
                st.info("当前筛选条件下没有命中记录。")
            else:
                st.markdown(f"**筛选结果（{len(sub)} 条命中记录，命中关系由规则词表自动匹配）**")
                st.dataframe(display_table(sub, ["doc_id", "region", "year", "keyword", "hit_count"]),
                             width="stretch", hide_index=True, height=min(280, 42 * len(sub) + 60))
                doc_ids = sub["doc_id"].dropna().astype(str).unique().tolist()
                doc_sel = st.selectbox("选择一篇文档查看计算过程与原文", doc_ids, key=f"ev_doc_{project_key}")
                doc_sub = sub[sub["doc_id"].astype(str) == doc_sel]
                show_all_sent = st.checkbox("展开全部证据句（不限于前 3 句）", key=f"ev_full_{project_key}")
                if doc_metrics is not None:
                    row = doc_metrics[doc_metrics["doc_id"].astype(str) == doc_sel]
                    if len(row):
                        d = row.iloc[0]
                        r_region = d.get("region", "")
                        r_year = year_label(d.get("year", "")) if "year" in d else "未标注"
                        st.markdown(f"**{doc_sel}** ｜ 地区—年份：{r_region or '未标注'} / {r_year} ｜ 文件：{d['file_name']}"
                                    + (f"（{d['relative_path']}）" if "relative_path" in d and isinstance(d.get("relative_path"), str) and d.get("relative_path") else ""))
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("有效字数", int(d["effective_char_count"]))
                        m2.metric("关键词命中次数", int(d["keyword_hits"]))
                        m3.metric("每万字密度", _d2(d['topic_per_10k']), help="关键词命中次数 ÷ 有效正文字数 × 10000")
                        m4.metric("议题句占比", f"{float(d['topic_sentence_share']):.2%}")
                        st.caption(f"计算过程：{int(d['keyword_hits'])} ÷ {int(d['effective_char_count'])} × 10000 = {d['topic_per_10k']}；"
                                   f"议题句 {int(d['topic_sentence_count'])} / 总句数 {int(d['sentence_count'])}。")
                        meta_bits = []
                        if "protocol_version" in d and isinstance(d.get("protocol_version"), str):
                            meta_bits.append(f"协议版本：{d['protocol_version']}")
                        if "doc_sha256" in d and isinstance(d.get("doc_sha256"), str) and d.get("doc_sha256"):
                            meta_bits.append(f"文件哈希：{d['doc_sha256'][:16]}…")
                        if meta_bits:
                            st.caption(" ｜ ".join(meta_bits))
                st.markdown("**命中的原文句子**")
                for _, r in doc_sub.iterrows():
                    sents = [s.strip() for s in str(r["evidence_sentences"]).split(" || ") if s.strip()]
                    total_sent = int(r.get("sentence_matches")) if "sentence_matches" in r and pd.notna(r.get("sentence_matches")) else len(sents)
                    truncated = bool(r.get("is_truncated")) if "is_truncated" in r else False
                    st.markdown(f"- 关键词“{r['keyword']}”（计入命中 {int(r['hit_count'])} 次，命中句子 {total_sent} 句）")
                    shown = sents if show_all_sent else sents[:3]
                    for s in shown:
                        st.markdown(f"  > {s}")
                    if not show_all_sent and (len(sents) > 3 or total_sent > 3):
                        st.caption(f"此处仅展示前 {min(3, len(sents))} 句（共命中 {total_sent} 句）"
                                   + ("；证据表每条关键词最多保存 10 句，其余请查看原文文件。" if truncated else "。"))

    # ================= 设置与导出 =================
    if wpage == "设置与导出":
        st.subheader("设置与导出")
        st.caption("运行全流程、导出可复现研究包，或调整研究设置。")

        # ---------- 卡片 1：运行全部流程 ----------
        with st.container(border=True):
            st.markdown("#### 运行全部流程")
            st.caption("依次执行：语料检查 → 文本测量 → 外部融合 → 描述统计 → 差异分析 → 稳健性检查 → 导出。"
                       "外部数据缺失时相关步骤记为“等待数据”，不阻断核心流程与导出。")
            if st.button("运行全部流程", key="btn_run_all"):
                with st.status("正在运行全部流程…", expanded=True) as status_box:
                    def _progress(step, res):
                        txt = STATUS_CN.get(res.get("status"), res.get("status"))
                        status_box.write(f"{STATE_ICON.get(res.get('status'), '')} "
                                         f"{SHORT_STEP_LABELS.get(step, step)}：{txt}")
                    summary = agent.run_all(progress_cb=_progress)
                    status_box.update(
                        label=f"运行结束，总体状态：{STATUS_CN.get(summary['status'], summary['status'])}",
                        state="error" if summary["status"] == "error" else "complete", expanded=False)
                for k, res in summary["steps"].items():
                    if res.get("errors"):
                        st.caption(f"{STEP_LABELS.get(k, k)} 错误：" + "；".join(res["errors"]))
                step_states = run_state.step_states(protocol, WORK_ROOT)
                stale_steps = [s for s in STEP_ORDER if step_states.get(s, {}).get("stale")]
            # 一行淡色进度，紧贴在按钮下方
            st.markdown(progress_html(step_states), unsafe_allow_html=True)
            if stale_steps:
                st.caption("有小步骤已过期，建议重新运行后再导出（导出包内会附 STALE_WARNING.md）。")
            run_log = agent.read_run_log()
            with st.expander("查看运行记录与预检信息"):
                preflight = []
                if manifest is not None and len(manifest):
                    inc_n = int(manifest["include_status"].isin(["included", "excluded_central"]).sum())
                    preflight.append(f"语料清单已生成（纳入 {inc_n} 份）")
                else:
                    preflight.append("语料清单尚未生成")
                preflight.append(f"当前协议版本：{protocol.get('protocol_version', '')}")
                st.caption("预检：" + "；".join(preflight))
                if run_log:
                    st.markdown(f"**最近运行记录**（{run_log.get('run_at', '')}）")
                    rows = []
                    for k in STEP_ORDER:
                        res = run_log.get("steps", {}).get(k)
                        if res:
                            rows.append({"步骤": STEP_LABELS.get(k, k),
                                         "状态": STATUS_CN.get(res.get("status"), res.get("status")),
                                         "提示": "；".join(res.get("warnings", [])),
                                         "错误": "；".join(res.get("errors", []))})
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        # ---------- 卡片 2：导出研究包 ----------
        with st.container(border=True):
            st.markdown("#### 导出研究包")
            st.caption("打包当前项目的协议副本、数据、图表、报告、验证与稳健性结果、运行记录（不会包含其他项目配置）。")
            if stale_steps:
                st.warning("有步骤结果已过期，此时导出会在包内附带 STALE_WARNING.md；建议先重新运行过期步骤。")
            if st.button("导出研究包", type="primary", key="btn_export"):
                with st.spinner("正在打包…"):
                    res = agent.run_step("export_research_package")
                show_step_result(res)
            zip_path = OUTPUTS / "research_package.zip"
            pkg_path = OUTPUTS / "research_package"
            if zip_path.exists():
                st.download_button("下载研究包（ZIP）", zip_path.read_bytes(), file_name="research_package.zip")
                files = sorted(str(p.relative_to(pkg_path)).replace("\\", "/") for p in pkg_path.rglob("*") if p.is_file())
                with st.expander(f"查看文件列表（{len(files)} 个文件）"):
                    st.write("\n".join(f"- {f}" for f in files))

        # ---------- 折叠的次要设置 ----------
        with st.expander("研究设置：研究问题、假设与关键词"):
            kws_now = "、".join(protocol.get("keywords") or [])
            with st.form("edit_project"):
                q_val = st.text_area("研究问题", value=topic.get("research_question", ""), height=80)
                h_val = st.text_area("研究假设（可选，作为预注册记录随研究包导出）",
                                     value=topic.get("hypotheses", ""), height=90)
                k_val = st.text_area("关键词（逗号、顿号或换行分隔）", value=kws_now, height=110)
                saved_form = st.form_submit_button("保存修改", type="primary")
            if saved_form:
                try:
                    protocols.update_research_question(active_path, research_question=q_val,
                                                       definition=topic.get("definition", ""), hypotheses=h_val)
                    protocols.update_keywords(active_path, protocols.parse_keywords(k_val))
                    st.success("已保存（协议修订号与指纹已更新；如关键词有变化，请重新运行文本测量及之后的步骤）。")
                    st.rerun()
                except Exception as e:
                    st.error(f"保存失败：{e}")
            st.caption(f"协议版本：{protocol.get('protocol_version', '')} ｜ 修订号：r{protocol.get('protocol_revision', 1)} ｜ "
                       f"词典指纹：{protocol.get('dictionary_fingerprint', '')}")
            st.caption(f"语料来源：{safe_path_text(protocol['ingest']['corpus_dir'])}")
            hist = protocols.list_protocol_history(active_path)
            if hist:
                with st.expander(f"历史版本快照（{len(hist)} 个）"):
                    for h in hist:
                        st.caption(h.name)

        with st.expander("全部研究项目"):
            projects_table(active_path)

        with st.expander("删除当前研究（危险操作）"):
            st.caption("删除后，该研究的配置、上传语料、分析结果、历史快照和导出包都会被移除；内置资料库不受影响。")
            confirm_key = f"delete_confirm_{project_key}"
            if not st.session_state.get(confirm_key):
                if st.button("删除当前研究", key="btn_delete_project"):
                    st.session_state[confirm_key] = True
                    st.rerun()
            else:
                st.warning(f"确定要删除研究“{topic.get('name', '')}”吗？删除后不可恢复。")
                dc1, dc2 = st.columns(2)
                if dc1.button("确认删除", type="primary", key="btn_delete_confirm"):
                    try:
                        info = protocols.delete_protocol(WORK_ROOT, active_path)
                        st.session_state.pop(confirm_key, None)
                        remaining = protocols.list_protocols(WORK_ROOT)
                        if remaining:
                            st.session_state["_pending_project_selector"] = remaining[0]["label"]
                            st.session_state["active_protocol_path"] = str(remaining[0]["path"])
                        else:
                            st.session_state["_pending_project_selector"] = NEW_OPTION
                            st.session_state.pop("active_protocol_path", None)
                        st.session_state["_pending_reset_widgets"] = True
                        st.session_state["_flash_success"] = f"已删除研究“{info['name']}”。"
                        st.rerun()
                    except Exception as e:
                        st.error(f"删除失败：{e}")
                if dc2.button("取消", key="btn_delete_cancel"):
                    st.session_state.pop(confirm_key, None)
                    st.rerun()


# ---------------- 常用资料库 ----------------
def render_resources():
    st.title("常用资料库")
    st.caption("提供原始语料、统计数据和参考词表，不预设研究题目。")

    st.subheader("1. 政府工作报告（2015—2025）")
    ov = resources.corpus_overview(APP_ROOT)
    if ov["exists"]:
        st.write(f"- 文件数：{ov['files']} 份；年份：{ov['years'][0]}—{ov['years'][1]}；单位：{ov['regions']} 个（含国务院）")
        st.caption("文件命名：年份_地区.md。新建研究时可选择“使用内置政府工作报告”；国务院报告自动单列。")
    else:
        st.warning("内置语料不存在。")

    st.divider()
    st.subheader("2. 省域宏观统计（2015—2025）")
    so = resources.stats_overview(APP_ROOT)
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
                    resources.copy_stats_to_project(APP_ROOT, protocol, dest_root=WORK_ROOT)
                    st.success("已复制到当前项目的外部数据目录。")
                except Exception as e:
                    st.error(f"复制失败：{e}")
        else:
            st.caption("创建研究项目后可复制到项目外部数据目录。")
        doc_path = resources.builtin_stats_doc(APP_ROOT)
        if doc_path.exists():
            with st.expander("数据来源与口径"):
                st.markdown(read_text(doc_path))
    else:
        st.warning("内置统计数据不存在。")

    st.divider()
    st.subheader("3. 参考词表")
    st.caption("仅供参考。新建研究时可将词表填入关键词输入框，再按需修改。")
    dicts = resources.list_dictionaries(APP_ROOT)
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
