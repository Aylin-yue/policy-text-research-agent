# -*- coding: utf-8 -*-
"""针对审查修复（版本指纹、过期判定、导出隔离、外部数据规则、证据口径、LLM 配置）的测试。"""
import zipfile

import pandas as pd
import pytest

from conftest import make_project

from workflows import llm, protocols, reporting, state
from workflows.agent import ResearchWorkflowAgent
from workflows.cleaning import compute_metrics
from workflows.generic import _parse_generic_metadata


def _generic_project(tmp_path, name="数字乡村", keywords=("数字乡村", "智慧农业")):
    proj, _ = make_project(tmp_path)
    proto_path, project_dir = protocols.create_generic_protocol(
        proj, name=name, research_question="测试问题", keywords=list(keywords), min_effective_chars=10)
    corpus = project_dir / "corpus"
    (corpus / "2021_甲市.md").write_text(
        "2021年甲市政府工作报告：推进数字乡村建设，发展智慧农业，开展数字乡村试点。", encoding="utf-8")
    (corpus / "2022_甲市.md").write_text(
        "2022年甲市政府工作报告：继续推进数字乡村和智慧农业，扩大数字乡村覆盖范围。", encoding="utf-8")
    (corpus / "2021_乙市.md").write_text(
        "2021年乙市政府工作报告：发展工业经济，推进产业园区和交通基础设施建设。", encoding="utf-8")
    return proj, proto_path, project_dir


# ---------------- 协议版本 / 指纹 / 历史快照 ----------------

def test_protocol_fingerprint_revision_and_history(tmp_path):
    proj, proto_path, _ = _generic_project(tmp_path)
    d1 = protocols.load_yaml_file(proto_path)
    assert d1["protocol_revision"] == 1
    assert len(d1["dictionary_fingerprint"]) == 12
    assert d1["protocol_version"].endswith(d1["dictionary_fingerprint"][:8])
    assert d1["topic"]["keyword_source"] == "manual"
    old_version = d1["protocol_version"]

    protocols.update_keywords(proto_path, ["数字乡村", "智慧农业", "乡村振兴"])
    d2 = protocols.load_yaml_file(proto_path)
    assert d2["protocol_revision"] == 2
    assert d2["dictionary_fingerprint"] != d1["dictionary_fingerprint"]
    assert d2["protocol_version"] != old_version
    hist = protocols.list_protocol_history(proto_path)
    assert len(hist) == 1
    assert protocols.load_yaml_file(hist[0])["keywords"] == ["数字乡村", "智慧农业"]
    # 历史快照目录不影响项目列表
    assert len(protocols.list_protocols(proj)) == 1
    # 关键词没变化时不升版本、不重复快照
    protocols.update_keywords(proto_path, ["数字乡村", "智慧农业", "乡村振兴"])
    assert protocols.load_yaml_file(proto_path)["protocol_revision"] == 2
    assert len(protocols.list_protocol_history(proto_path)) == 1


def test_generic_protocol_records_keyword_source(tmp_path):
    proj, _ = make_project(tmp_path)
    p, _ = protocols.create_generic_protocol(
        proj, name="AI 议题", keywords=["人工智能"], keyword_source="llm_suggestion",
        keyword_source_note="模型 qwen-plus，人工确认于表单")
    d = protocols.load_yaml_file(p)
    assert d["topic"]["keyword_source"] == "llm_suggestion"
    assert "人工确认" in d["topic"]["dictionary_source"]
    assert "qwen-plus" in d["topic"]["dictionary_source"]


# ---------------- 运行状态 / 过期判定 ----------------

def test_stale_detection_and_run_log_merge(tmp_path):
    proj, proto_path, project_dir = _generic_project(tmp_path)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    assert (project_dir / "outputs" / "run_state.json").exists()

    st = state.step_states(agent.protocol, proj)
    assert st["ingest_and_validate_corpus"]["fresh"] is True
    assert st["build_attention_dataset"]["fresh"] is True
    assert st["merge_external_panel"]["state"] == "not_run"

    # 修改关键词：语料检查不过期，测量步骤过期
    protocols.update_keywords(proto_path, ["数字乡村", "智慧农业", "乡村振兴"])
    agent2 = ResearchWorkflowAgent(proto_path, project_root=proj)
    st2 = state.step_states(agent2.protocol, proj)
    assert st2["ingest_and_validate_corpus"]["fresh"] is True
    assert st2["build_attention_dataset"]["stale"] is True
    assert "变更" in st2["build_attention_dataset"]["reason"]

    # 新 agent 只跑一步，run_log 仍保留此前的步骤（不再只剩最后一步）
    agent2.run_step("build_attention_dataset")
    log = agent2.read_run_log()
    assert "ingest_and_validate_corpus" in log["steps"]
    assert "build_attention_dataset" in log["steps"]
    st3 = state.step_states(agent2.protocol, proj)
    assert st3["build_attention_dataset"]["fresh"] is True


def test_stale_ready_panel_not_used_for_report(tmp_path):
    proj, proto_path, project_dir = _generic_project(tmp_path)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    ext = project_dir / "data" / "external" / "ext.csv"
    ext.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"province": "甲市", "year": 2021, "gdp": 1.0},
        {"province": "甲市", "year": 2022, "gdp": 1.2},
        {"province": "乙市", "year": 2021, "gdp": 0.8},
    ]).to_csv(ext, index=False, encoding="utf-8-sig")
    res = agent.run_step("merge_external_panel")
    assert res["status"] in ("ok", "warning")
    r1 = reporting.prepare_report_data(agent.protocol, proj)
    assert r1["ready"] is True
    assert "gdp" in r1["panel"].columns
    assert r1["stale_note"] == ""

    # 改关键词后融合结果过期：报告改用最新的地区—年份测量数据，并给出提示
    protocols.update_keywords(proto_path, ["数字乡村", "智慧农业", "乡村振兴"])
    agent2 = ResearchWorkflowAgent(proto_path, project_root=proj)
    r2 = reporting.prepare_report_data(agent2.protocol, proj)
    assert r2["ready"] is True
    assert r2["stale_note"] != ""
    assert "gdp" not in r2["panel"].columns


# ---------------- 导出隔离 / 过期提示 ----------------

def test_export_only_current_protocol_and_stale_warning(tmp_path):
    proj, proto_path, project_dir = _generic_project(tmp_path, name="项目一")
    other_path, _ = protocols.create_generic_protocol(
        proj, name="别人家的项目", keywords=["词X"], min_effective_chars=10)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    summary = agent.run_all()
    assert summary["status"] == "warning"

    with zipfile.ZipFile(project_dir / "outputs" / "research_package.zip") as z:
        names = z.namelist()
    assert f"configs/{proto_path.name}" in names
    assert f"configs/{other_path.name}" not in names
    assert not any(n.startswith("configs/topics/") for n in names)
    assert "STALE_WARNING.md" not in names
    readme = (project_dir / "outputs" / "research_package" / "README_research_package.md").read_text(encoding="utf-8")
    assert f"python main.py --config configs/{proto_path.name} --all" in readme

    # 修改关键词后不重跑直接导出：给出过期警告并写入 STALE_WARNING.md
    protocols.update_keywords(proto_path, ["数字乡村", "智慧农业", "乡村振兴"])
    agent2 = ResearchWorkflowAgent(proto_path, project_root=proj)
    res = agent2.run_step("export_research_package")
    assert res["status"] == "warning"
    assert any("过期" in w for w in res["warnings"])
    assert (project_dir / "outputs" / "research_package" / "STALE_WARNING.md").exists()
    with zipfile.ZipFile(project_dir / "outputs" / "research_package.zip") as z:
        assert "STALE_WARNING.md" in z.namelist()


# ---------------- 外部数据规则 ----------------

def test_generic_external_conflicting_duplicates_block_merge(tmp_path):
    proj, proto_path, project_dir = _generic_project(tmp_path)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    ext = project_dir / "data" / "external" / "ext.csv"
    ext.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"province": "甲市", "year": 2021, "gdp": 1.0},
        {"province": "甲市", "year": 2021, "gdp": 2.0},  # 冲突
        {"province": "乙市", "year": 2021, "gdp": 0.8},
    ]).to_csv(ext, index=False, encoding="utf-8-sig")
    res = agent.run_step("merge_external_panel")
    assert res["status"] == "error"
    assert any("不一致" in e for e in res["errors"])
    assert not (project_dir / "data" / "processed" / "analysis_ready_panel.csv").exists()

    # 值一致的重复可以放行：去重并警告
    pd.DataFrame([
        {"province": "甲市", "year": 2021, "gdp": 1.0},
        {"province": "甲市", "year": 2021, "gdp": 1.0},
        {"province": "乙市", "year": 2021, "gdp": 0.8},
    ]).to_csv(ext, index=False, encoding="utf-8-sig")
    res2 = agent.run_step("merge_external_panel")
    assert res2["status"] in ("ok", "warning")
    assert any("重复" in w for w in res2["warnings"])
    assert (project_dir / "data" / "processed" / "analysis_ready_panel.csv").exists()


def test_dup_columns_excluded_from_predictors(tmp_path):
    proj, proto_path, project_dir = _generic_project(tmp_path)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    ext_dir = project_dir / "data" / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"province": "甲市", "year": 2021, "gdp": 1.0, "x": 1.0},
        {"province": "甲市", "year": 2022, "gdp": 1.2, "x": 1.4},
        {"province": "乙市", "year": 2021, "gdp": 0.8, "x": 0.6},
        {"province": "乙市", "year": 2022, "gdp": 0.9, "x": 0.7},
    ]).to_csv(ext_dir / "a.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([
        {"province": "甲市", "year": 2021, "gdp": 1.0, "y": 5.0},
        {"province": "甲市", "year": 2022, "gdp": 1.2, "y": 5.5},
        {"province": "乙市", "year": 2021, "gdp": 0.8, "y": 4.0},
        {"province": "乙市", "year": 2022, "gdp": 0.9, "y": 4.4},
    ]).to_csv(ext_dir / "b.csv", index=False, encoding="utf-8-sig")
    res = agent.run_step("merge_external_panel")
    assert res["status"] in ("ok", "warning")
    assert any("_dup" in w for w in res["warnings"])
    ready = pd.read_csv(project_dir / "data" / "processed" / "analysis_ready_panel.csv")
    assert "gdp_dup" in ready.columns and "y" in ready.columns

    assoc = agent.run_step("run_preregistered_models")
    assert assoc["status"] in ("ok", "warning")
    corr = pd.read_csv(project_dir / "outputs" / "association_correlations.csv")
    assert not any(str(v).endswith("_dup") for v in corr["variable"])
    rd = reporting.prepare_report_data(agent.protocol, proj)
    assert not any(v.endswith("_dup") for v in rd["ext_vars"])


def test_generic_metadata_region_fallback(tmp_path):
    for name, expect_region in [("2024_工作报告.md", ""),
                                ("2024_某某省.md", "某某省"),
                                ("2024_甲市.md", "甲市"),
                                ("2024_notes.md", "")]:
        p = tmp_path / name
        p.write_text("x", encoding="utf-8")
        year, region = _parse_generic_metadata(p)
        assert year == 2024
        assert region == expect_region, (name, region)


# ---------------- 证据口径 ----------------

def test_evidence_matches_longest_match_and_truncation_flag():
    raw = "推动人工智能+发展。人工智能应用。"
    m = compute_metrics(raw, ["人工智能+", "人工智能"], "test")
    assert m["per_keyword"]["人工智能+"] == 1
    assert m["per_keyword"]["人工智能"] == 1
    # 含“人工智能+”的句子只计入“人工智能+”，不再因子串关系出现在“人工智能”的证据里
    assert m["evidence_meta"]["人工智能"]["sentence_matches"] == 1
    assert len(m["evidence"]["人工智能"]) == 1
    assert "人工智能应用" in m["evidence"]["人工智能"][0]
    assert m["evidence_meta"]["人工智能+"]["sentence_matches"] == 1
    assert m["evidence_meta"]["人工智能+"]["is_truncated"] is False

    many = "。".join(["数字乡村建设"] * 12) + "。"
    m2 = compute_metrics(many, ["数字乡村"], "test")
    assert m2["evidence_meta"]["数字乡村"]["sentence_matches"] == 12
    assert m2["evidence_meta"]["数字乡村"]["is_truncated"] is True
    assert len(m2["evidence"]["数字乡村"]) == 10


def test_generic_evidence_table_has_meta_columns(tmp_path):
    proj, proto_path, project_dir = _generic_project(tmp_path)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    ev = pd.read_csv(project_dir / "data" / "processed" / "topic_evidence.csv")
    assert {"sentence_matches", "is_truncated"}.issubset(ev.columns)
    assert (ev["sentence_matches"] >= 1).all()


# ---------------- LLM 配置解析 ----------------

def test_llm_deepseek_status_resolution(monkeypatch):
    for k in ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    s = llm.get_llm_status()
    assert s["configured"] is False and s["source"] == "未配置"
    assert s["base_url"] == llm.DEFAULT_BASE_URL and s["model"] == llm.DEFAULT_MODEL

    monkeypatch.setenv("DEEPSEEK_API_KEY", "d-key")
    s = llm.get_llm_status()
    assert s["configured"] is True and "DEEPSEEK_API_KEY" in s["source"]
    assert s["base_url"] == "https://api.deepseek.com" and s["model"] == "deepseek-chat"

    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")
    assert llm.get_llm_status()["model"] == "deepseek-reasoner"
    s = llm.get_llm_status("session-key")
    assert s["configured"] is True and s["source"] == "会话输入"
