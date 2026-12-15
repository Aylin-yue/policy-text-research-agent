# -*- coding: utf-8 -*-
import pandas as pd
from conftest import make_project

from workflows.agent import ResearchWorkflowAgent


def _prep(proj, proto):
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    agent.run_step("ingest_and_validate_corpus")
    agent.run_step("build_attention_dataset")
    return agent


def test_external_waiting_when_no_files(tmp_path):
    proj, proto = make_project(tmp_path)
    agent = _prep(proj, proto)
    res = agent.run_step("merge_external_panel")
    assert res["status"] == "waiting_data"
    assert res["can_continue"] is True
    assert not (proj / "data/processed/analysis_ready_panel.csv").exists()
    assert (proj / "outputs/external_merge_report.md").exists()


def test_external_merge_and_unmatched(tmp_path):
    proj, proto = make_project(tmp_path, provinces=("北京市", "上海市"), years=(2020, 2021))
    agent = _prep(proj, proto)
    pd.DataFrame([
        {"province": "北京市", "year": 2020, "x1": 1.0, "x2": 2.0},
        {"province": "北京", "year": 2021, "x1": 1.5, "x2": 2.5},
        {"province": "上海市", "year": 2020, "x1": 2.0, "x2": 3.0},
        {"province": "上海市", "year": 2021, "x1": 2.5, "x2": 3.5},
        {"province": "广东省", "year": 2020, "x1": 9.0, "x2": 9.0},
    ]).to_csv(proj / "data/external/ext.csv", index=False)
    res = agent.run_step("merge_external_panel")
    assert res["status"] in ("ok", "warning")
    assert res["counts"]["matched"] == 4
    assert res["counts"]["unmatched_external"] == 1
    ready = pd.read_csv(proj / "data/processed/analysis_ready_panel.csv")
    assert {"x1", "x2"}.issubset(ready.columns)
    assert len(ready) == 4
    assert (proj / "outputs/external_unmatched.csv").exists()
    assert (proj / "outputs/external_variable_profile.csv").exists()


def test_external_duplicate_and_missing_columns(tmp_path):
    proj, proto = make_project(tmp_path, provinces=("北京市", "上海市"), years=(2020, 2021))
    agent = _prep(proj, proto)
    pd.DataFrame([
        {"province": "北京市", "year": 2020, "x1": 1.0},
        {"province": "北京市", "year": 2020, "x1": 2.0},
        {"province": "上海市", "year": 2021, "x1": 3.0},
    ]).to_csv(proj / "data/external/dup.csv", index=False)
    pd.DataFrame([{"province": "北京市", "x1": 1.0}]).to_csv(proj / "data/external/noyear.csv", index=False)
    res = agent.run_step("merge_external_panel")
    assert res["status"] in ("warning", "ok")
    assert any("重复" in w for w in res["warnings"])
    assert any("缺少必需列" in w for w in res["warnings"])
    ready = pd.read_csv(proj / "data/processed/analysis_ready_panel.csv")
    assert {"x1"}.issubset(ready.columns)
