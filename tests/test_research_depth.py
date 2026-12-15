# -*- coding: utf-8 -*-
"""研究层面增强的测试：稳健性检查、人工金标准验证、预注册假设与回归拟合信息。"""
import shutil
import zipfile

import pandas as pd
import pytest

from conftest import make_project, ROOT

from workflows import protocols, validation
from workflows.agent import ResearchWorkflowAgent


def _generic_with_data(tmp_path, with_ext=True, copy_dicts=True):
    proj, _ = make_project(tmp_path)
    proto_path, project_dir = protocols.create_generic_protocol(
        proj, name="数字乡村", research_question="数字乡村注意力的差异",
        keywords=["数字乡村", "智慧农业", "乡村振兴"], min_effective_chars=10,
        hypotheses="H1：各地数字乡村注意力存在差异；H2：经济资源与注意力正相关")
    corpus = project_dir / "corpus"
    places = ["甲市", "乙市", "丙市", "丁市", "戊市"]
    years = [2020, 2021, 2022]
    rows = []
    for i, p in enumerate(places):
        for j, y in enumerate(years):
            reps = 1 + ((i + j) % 3)
            if (i + j) % 2 == 0:
                text = (f"{y}年{p}政府工作报告：推动工业经济、交通基础设施与产业园区建设，"
                        "促进经济高质量发展。") * (1 + (i % 2))
            else:
                text = ("推进数字乡村建设，发展智慧农业。" * reps) + \
                       f"{y}年{p}政府工作报告：推动乡村振兴与产业发展。"
            (corpus / f"{y}_{p}.md").write_text(text, encoding="utf-8")
            rows.append({"province": p, "year": y,
                         "gdp": round(1.0 + i * 0.3 + j * 0.1 + (i * j % 2) * 0.2, 3),
                         "fiscal": round(0.5 + i * 0.1 + j * 0.05, 3)})
    if with_ext:
        ext = project_dir / "data" / "external"
        ext.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(ext / "ext.csv", index=False, encoding="utf-8-sig")
    if copy_dicts:
        src = ROOT / "resources" / "参考词表"
        if src.exists():
            shutil.copytree(src, proj / "resources" / "参考词表")
    return proj, proto_path, project_dir


def test_hypotheses_recorded_in_protocol_and_export(tmp_path):
    proj, proto_path, project_dir = _generic_with_data(tmp_path, with_ext=True)
    d = protocols.load_yaml_file(proto_path)
    assert "H1" in d["topic"]["hypotheses"]

    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    summary = agent.run_all()
    assert summary["step_statuses"]["run_robustness_checks"] in ("ok", "warning")
    assert (project_dir / "outputs" / "association_fit.json").exists()

    with zipfile.ZipFile(project_dir / "outputs" / "research_package.zip") as z:
        names = z.namelist()
    for expected in ["outputs/robustness_report.md", "outputs/robustness_metrics.csv",
                     "outputs/robustness_leave_one_out.csv", "outputs/association_fit.json"]:
        assert expected in names
    readme = (project_dir / "outputs" / "research_package" / "README_research_package.md").read_text(encoding="utf-8")
    assert "H1：各地数字乡村注意力存在差异" in readme
    tpl = (project_dir / "outputs" / "research_package" / "研究总结模板.md").read_text(encoding="utf-8")
    assert "H1：各地数字乡村注意力存在差异" in tpl


def test_robustness_outputs_and_report(tmp_path):
    proj, proto_path, project_dir = _generic_with_data(tmp_path, with_ext=False)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    for s in ["ingest_and_validate_corpus", "build_attention_dataset", "run_descriptive_analysis"]:
        agent.run_step(s)
    res = agent.run_step("run_robustness_checks")
    assert res["status"] in ("ok", "warning"), res
    out = project_dir / "outputs"
    assert (out / "robustness_report.md").exists()
    met = pd.read_csv(out / "robustness_metrics.csv")
    assert {"region", "year", "topic_per_10k", "topic_sentence_share",
            "raw_denominator_per_10k", "mentioned_doc_share"}.issubset(met.columns)
    assert len(met) == 15

    loo = pd.read_csv(out / "robustness_leave_one_out.csv")
    assert set(loo["关键词"]) == {"数字乡村", "智慧农业", "乡村振兴"}
    # 留一关键词后的整体 Spearman 应在 [0, 1] 内，且主关键词剔除后通常仍高度一致
    vals = pd.to_numeric(loo["剔除后整体Spearman"], errors="coerce").dropna()
    assert len(vals) == 3
    assert ((vals >= -1.0) & (vals <= 1.0)).all()

    # 相近参考词表（数字乡村 窄/中/宽口径）被纳入替代词典敏感性检查
    dict_csv = out / "robustness_dictionary_sensitivity.csv"
    assert dict_csv.exists()
    dd = pd.read_csv(dict_csv)
    assert len(dd) >= 1
    assert dd["替代词典"].str.contains("数字乡村").any()

    rep = (out / "robustness_report.md").read_text(encoding="utf-8")
    for sec in ["## 一、分布与口径诊断", "## 二、替代指标与主指标的一致性",
                "## 三、留一关键词敏感性", "## 四、替代词典敏感性", "## 五、解读边界"]:
        assert sec in rep
    assert res["counts"]["observations"] == 15
    assert res["counts"]["keywords"] == 3


def test_robustness_skipped_in_fixed_mode(tmp_path):
    proj, proto = make_project(tmp_path)
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    res = agent.run_step("run_robustness_checks")
    assert res["status"] == "skipped"


def test_validation_sample_and_metrics(tmp_path):
    proj, proto_path, project_dir = _generic_with_data(tmp_path, with_ext=False)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")

    # 缺少标注列 → 报错
    bad = agent.run_step("run_robustness_checks")  # 无误，仅确保鲁棒性步骤不相互影响
    r_bad = validation.evaluate_validation(agent.protocol, proj, df=pd.DataFrame({"x": [1]}))
    assert r_bad["status"] == "error"

    built = validation.build_validation_sample(agent.protocol, proj, n_docs=6)
    assert built["status"] == "ok", built
    sample_path = project_dir / "outputs" / "validation_sample.csv"
    assert sample_path.exists()
    sample = pd.read_csv(sample_path)
    assert len(sample) == 6
    assert set(["human_is_topic", "human_note", "doc_id", "mentioned"]).issubset(sample.columns)

    # 按“命中/未命中各半”分层：6 篇中应有正例与负例
    # 构造人工标注：先与 predicted 完全一致，再翻转一条 TP→FN、一条 TN→FP
    sample["human_is_topic"] = sample["mentioned"].astype(int)
    pred = sample["mentioned"].astype(int).tolist()
    idx_pos = next(i for i, v in enumerate(pred) if v == 1)
    idx_neg = next(i for i, v in enumerate(pred) if v == 0)
    human = pred.copy()
    human[idx_pos] = 0  # FN
    human[idx_neg] = 1  # FP
    sample["human_is_topic"] = human
    rv = validation.evaluate_validation(agent.protocol, proj, df=sample)
    assert rv["status"] in ("ok", "warning"), rv
    c = rv["counts"]
    tp = sum(1 for h, p in zip(human, pred) if h == 1 and p == 1)
    fp = sum(1 for h, p in zip(human, pred) if h == 0 and p == 1)
    fn = sum(1 for h, p in zip(human, pred) if h == 1 and p == 0)
    tn = sum(1 for h, p in zip(human, pred) if h == 0 and p == 0)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (tp, fp, fn, tn)
    n = tp + fp + fn + tn
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    expected_kappa = ((tp + tn) / n - pe) / (1 - pe)
    assert c["kappa"] == pytest.approx(round(expected_kappa, 4), abs=1e-3)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
        assert c["f1"] == pytest.approx(round(f1, 4), abs=1e-3)
        assert c["precision"] == pytest.approx(round(precision, 4), abs=1e-3)
        assert c["recall"] == pytest.approx(round(recall, 4), abs=1e-3)
    assert (project_dir / "outputs" / "validation_report.md").exists()
    assert (project_dir / "outputs" / "validation_scored.csv").exists()
    rep = (project_dir / "outputs" / "validation_report.md").read_text(encoding="utf-8")
    assert "混淆矩阵" in rep and "Cohen's Kappa" in rep


def test_perfect_validation_metrics(tmp_path):
    proj, proto_path, project_dir = _generic_with_data(tmp_path, with_ext=False)
    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    validation.build_validation_sample(agent.protocol, proj, n_docs=8)
    sample = pd.read_csv(project_dir / "outputs" / "validation_sample.csv")
    sample["human_is_topic"] = sample["mentioned"].astype(int)
    rv = validation.evaluate_validation(agent.protocol, proj, df=sample)
    c = rv["counts"]
    assert c["precision"] == 1.0 and c["recall"] == 1.0 and c["f1"] == 1.0 and c["accuracy"] == 1.0
    if c["tp"] + c["fp"] > 0 and c["fn"] + c["tn"] > 0:
        assert c["kappa"] == 1.0
    else:
        assert c["kappa"] is None  # 期望一致率=1 时无法定义 Kappa
