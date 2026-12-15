# -*- coding: utf-8 -*-
import pandas as pd
from conftest import make_project, add_report, default_reports

from workflows.agent import ResearchWorkflowAgent


def _run(proj, proto, steps):
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    res = None
    for s in steps:
        res = agent.run_step(s)
    return res


def test_panel_evidence_and_central_excluded(tmp_path):
    proj, proto = make_project(tmp_path)
    res = _run(proj, proto, ["ingest_and_validate_corpus", "build_attention_dataset"])
    assert res["status"] == "ok"
    panel = pd.read_csv(proj / "data/processed/province_year_attention.csv")
    assert set(panel["province"]) == {"北京市", "上海市"}
    assert len(panel) == 4
    assert "国务院" not in set(panel["province"])
    central = pd.read_csv(proj / "data/processed/central_attention.csv")
    assert set(central["region"]) == {"国务院"} and len(central) == 2
    row = panel[(panel["province"] == "北京市") & (panel["year"] == 2020)].iloc[0]
    assert row["protocol_version"] == "test-v1"
    assert row["keyword_hits"] > 0
    expected = round(row["keyword_hits"] / row["effective_char_count"] * 10000, 4)
    assert abs(float(row["attention_per_10k"]) - expected) < 1e-6
    ev = pd.read_csv(proj / "data/processed/keyword_evidence.csv")
    evrow = ev[(ev["province"] == "北京市") & (ev["year"] == 2020) & (ev["keyword"] == "人工智能")].iloc[0]
    assert evrow["hit_count"] >= 1
    assert "人工智能" in evrow["evidence_sentences"]
    assert evrow["doc_sha256"] == row["doc_sha256"]


def test_missing_not_filled_zero_and_incremental_update(tmp_path):
    reports = default_reports(("北京市", "上海市"), (2020, 2021))
    reports.pop("2021_上海市.md")
    proj, proto = make_project(tmp_path, reports=reports)
    _run(proj, proto, ["ingest_and_validate_corpus", "build_attention_dataset"])
    panel = pd.read_csv(proj / "data/processed/province_year_attention.csv")
    assert len(panel) == 3
    assert len(panel[(panel["province"] == "上海市") & (panel["year"] == 2021)]) == 0
    # 新增一份合法年度报告，无需修改引擎代码
    add_report(proj, "2021_上海市.md",
               "# 报告\n\n2021年上海市政府工作报告：推动人工智能和大模型发展，加快算力建设，促进产业创新。")
    res = _run(proj, proto, ["ingest_and_validate_corpus", "build_attention_dataset"])
    assert res["status"] == "ok"
    panel2 = pd.read_csv(proj / "data/processed/province_year_attention.csv")
    assert len(panel2) == 4
    assert len(panel2[(panel2["province"] == "上海市") & (panel2["year"] == 2021)]) == 1


def test_reproducible_core_outputs(tmp_path):
    proj, proto = make_project(tmp_path)
    _run(proj, proto, ["ingest_and_validate_corpus", "build_attention_dataset"])
    files = ["province_year_attention.csv", "keyword_evidence.csv", "corpus_manifest.csv"]
    first = {f: (proj / "data/processed" / f).read_bytes() for f in files}
    _run(proj, proto, ["ingest_and_validate_corpus", "build_attention_dataset"])
    for f in files:
        assert (proj / "data/processed" / f).read_bytes() == first[f]
