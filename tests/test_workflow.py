# -*- coding: utf-8 -*-
import json
import zipfile
from conftest import make_project

from workflows.agent import ResearchWorkflowAgent, STEP_ORDER


def test_run_all_and_export_package(tmp_path):
    proj, proto = make_project(tmp_path)
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    summary = agent.run_all()
    st = summary["step_statuses"]
    assert st["ingest_and_validate_corpus"] in ("ok", "warning")
    assert st["build_attention_dataset"] == "ok"
    assert st["merge_external_panel"] == "waiting_data"
    assert st["run_descriptive_analysis"] == "ok"
    assert st["run_preregistered_models"] == "waiting_data"
    assert st["export_research_package"] == "ok"
    for p in ["data/processed/province_year_attention.csv",
              "data/processed/keyword_evidence.csv",
              "outputs/descriptive_report.md",
              "outputs/research_package.zip"]:
        assert (proj / p).exists(), p
    log = json.loads((proj / "outputs/run_log.json").read_text(encoding="utf-8"))
    assert "run_at" in log
    assert set(log["steps"]) == set(STEP_ORDER)
    with zipfile.ZipFile(proj / "outputs/research_package.zip") as z:
        names = z.namelist()
    assert "configs/research_protocol_v1.yaml" in names
    assert "data/processed/province_year_attention.csv" in names
    assert "研究总结模板.md" in names
    tpl = (proj / "outputs/research_package/研究总结模板.md").read_text(encoding="utf-8")
    assert "待研究者解释" in tpl
    rep = (proj / "outputs/descriptive_report.md").read_text(encoding="utf-8")
    assert "差异显著" not in rep
    assert "驱动" not in rep
    assert "持续上升" not in rep


def test_unknown_step_returns_error(tmp_path):
    proj, proto = make_project(tmp_path)
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    res = agent.run_step("nope")
    assert res["status"] == "error"
