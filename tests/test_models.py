# -*- coding: utf-8 -*-
import pandas as pd
from conftest import make_project

from workflows.agent import ResearchWorkflowAgent


def test_models_waiting_external(tmp_path):
    proj, proto = make_project(tmp_path)
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    for s in ["ingest_and_validate_corpus", "build_attention_dataset", "merge_external_panel",
              "run_descriptive_analysis", "run_preregistered_models"]:
        res = agent.run_step(s)
    assert res["status"] == "waiting_data"
    assert "等待外部统计数据" in (proj / "outputs/model_results.md").read_text(encoding="utf-8")


def test_models_run_with_external_fixture(tmp_path):
    provinces = ("北京市", "上海市", "广东省", "江苏省", "浙江省")
    years = (2017, 2018, 2019, 2020, 2021)
    models = [{"id": "m1", "description": "测试基线", "outcome": "attention_per_10k",
               "predictors": ["x1", "x2"], "fixed_effects": ["province", "year"],
               "cluster": "province"}]
    reports = {}
    for i, p in enumerate(provinces):
        for j, y in enumerate(years):
            reps = 1 + ((i + j) % 4)
            reports[f"{y}_{p}.md"] = (
                "# 报告\n\n"
                + "推动人工智能和大模型发展，加快算力建设。" * reps
                + f"{y}年{p}政府工作报告，促进产业创新与高质量发展。")
        reports[f"{y}_国务院.md"] = (
            f"# 报告\n\n{y}年国务院政府工作报告：推动人工智能发展，加强算力布局。")
    proj, proto = make_project(tmp_path, provinces=provinces, years=years,
                               models=models, reports=reports)
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    rows = []
    for i, p in enumerate(provinces):
        for j, y in enumerate(years):
            rows.append({
                "province": p, "year": y,
                "x1": round((i + 1) * 0.3 + (j + 1) * 0.7 + ((i * j) % 3) * 0.4, 4),
                "x2": round((i + 1) * (j + 1) * 0.25 + (j % 2) * 1.1 + ((i + j) % 2) * 0.6, 4),
            })
    pd.DataFrame(rows).to_csv(proj / "data/external/ext_model.csv", index=False)
    agent.run_step("merge_external_panel")
    res = agent.run_step("run_preregistered_models")
    assert res["status"] in ("ok", "warning"), res
    assert res["counts"]["models_run"] == 1
    tab_path = proj / "outputs/model_results_m1.csv"
    assert tab_path.exists()
    tab = pd.read_csv(tab_path)
    assert {"x1", "x2"}.issubset(set(tab["term"]))
    report = (proj / "outputs/model_results.md").read_text(encoding="utf-8")
    assert "统计关联" in report
    assert "不代表因果" in report
