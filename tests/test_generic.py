# -*- coding: utf-8 -*-
import zipfile

from conftest import make_project

from workflows import protocols
from workflows.agent import ResearchWorkflowAgent
from workflows.llm import parse_topic_suggestion


def test_generic_topic_pipeline(tmp_path):
    proj, _ = make_project(tmp_path)
    proto_path, project_dir = protocols.create_generic_protocol(
        proj, name="数字乡村", research_question="地方政府对数字乡村建设的注意力",
        keywords=["数字乡村", "智慧农业"], min_effective_chars=10)
    corpus = project_dir / "corpus"
    (corpus / "2021_甲市.md").write_text(
        "2021年甲市政府工作报告：推进数字乡村建设，发展智慧农业，开展数字乡村试点。", encoding="utf-8")
    (corpus / "2022_甲市.md").write_text(
        "2022年甲市政府工作报告：继续推进数字乡村和智慧农业，扩大数字乡村覆盖范围。", encoding="utf-8")
    (corpus / "2021_乙市.md").write_text(
        "2021年乙市政府工作报告：发展工业经济，推进产业园区和交通基础设施建设。", encoding="utf-8")
    (corpus / "notes.md").write_text(
        "这是一份没有年份和地区标签的政策摘录，提到数字乡村和智慧农业。", encoding="utf-8")

    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    summary = agent.run_all()
    st = summary["step_statuses"]
    assert st["ingest_and_validate_corpus"] == "ok", summary
    assert st["build_attention_dataset"] == "ok"
    assert st["merge_external_panel"] == "waiting_data"
    assert st["run_descriptive_analysis"] == "ok"
    assert st["run_preregistered_models"] == "waiting_data"
    assert st["export_research_package"] == "ok"
    assert summary["status"] == "warning"

    out = project_dir / "data" / "processed"
    import pandas as pd
    doc = pd.read_csv(out / "doc_metrics.csv")
    assert len(doc) == 4
    ry = pd.read_csv(out / "region_year_metrics.csv")
    assert len(ry) == 3
    ev = pd.read_csv(out / "topic_evidence.csv")
    assert len(ev) > 0
    assert set(ev["keyword"]) == {"数字乡村", "智慧农业"}

    rep = (project_dir / "outputs" / "descriptive_report.md").read_text(encoding="utf-8")
    assert "数字乡村" in rep
    assert "差异显著" not in rep and "驱动" not in rep and "持续上升" not in rep
    with zipfile.ZipFile(project_dir / "outputs" / "research_package.zip") as z:
        names = z.namelist()
    assert "data/processed/doc_metrics.csv" in names
    assert "data/processed/topic_evidence.csv" in names
    assert "研究总结模板.md" in names


def test_protocols_active_and_keywords(tmp_path):
    proj, _ = make_project(tmp_path)
    assert protocols.parse_keywords("数字乡村，智慧农业、数字乡村\n算力") == ["数字乡村", "智慧农业", "算力"]
    proto_path, project_dir = protocols.create_generic_protocol(
        proj, name="测试议题", research_question="测试问题", keywords=["词A", "词B"])
    assert project_dir.exists()
    protocols.set_active_protocol(proj, proto_path)
    assert protocols.get_active_protocol_path(proj).resolve() == proto_path.resolve()
    items = protocols.list_protocols(proj)
    assert len(items) == 1
    assert items[0]["mode"] == "generic"


def test_generic_external_and_association(tmp_path):
    import pandas as pd
    proj, _ = make_project(tmp_path)
    proto_path, project_dir = protocols.create_generic_protocol(
        proj, name="数字乡村", research_question="数字乡村注意力的相关因素",
        keywords=["数字乡村", "智慧农业"], min_effective_chars=10)
    corpus = project_dir / "corpus"
    places = ["甲市", "乙市", "丙市", "丁市", "戊市"]
    years = [2020, 2021, 2022]
    ext_rows = []
    for i, p in enumerate(places):
        for j, y in enumerate(years):
            reps = 1 + ((i + j) % 4)
            (corpus / f"{y}_{p}.md").write_text(
                ("推进数字乡村建设，发展智慧农业。" * reps) + f"{y}年{p}政府工作报告：推动乡村振兴。" * 2,
                encoding="utf-8")
            ext_rows.append({"province": p, "year": y,
                             "gdp": round(3 + i * 1.1 + j * 0.4 + ((i + j) % 2) * 0.35, 2),
                             "fiscal": round(1 + i * 0.15 + j * 0.1 + ((i * j) % 2) * 0.2, 2)})
    ext_dir = project_dir / "data" / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ext_rows).to_csv(ext_dir / "ext_panel.csv", index=False, encoding="utf-8-sig")

    agent = ResearchWorkflowAgent(proto_path, project_root=proj)
    summary = agent.run_all()
    st = summary["step_statuses"]
    assert st["ingest_and_validate_corpus"] == "ok", summary
    assert st["build_attention_dataset"] == "ok"
    assert st["merge_external_panel"] in ("ok", "warning"), summary["steps"]["merge_external_panel"]
    assert st["run_descriptive_analysis"] == "ok"
    assert st["run_preregistered_models"] in ("ok", "warning"), summary["steps"]["run_preregistered_models"]
    assert st["export_research_package"] == "ok"

    out = project_dir / "data" / "processed"
    ready = pd.read_csv(out / "analysis_ready_panel.csv")
    assert len(ready) == 15
    assert "gdp" in ready.columns and "fiscal" in ready.columns
    assoc = (project_dir / "outputs" / "association_results.md").read_text(encoding="utf-8")
    assert "不代表因果" in assoc
    assert (project_dir / "outputs" / "association_correlations.csv").exists()
    assert (project_dir / "outputs" / "association_model.csv").exists()

    from workflows import reporting
    rdata = reporting.prepare_report_data(agent.protocol, proj)
    assert rdata["ready"] is True
    assert len(rdata["year_stats"]) == 3
    pair = reporting.pair_summary(rdata, "甲市", "乙市", "gdp")
    assert pair["province_a"] == "甲市" and pair["province_b"] == "乙市"
    assert pair["a"]["latest"] is not None and pair["b"]["latest"] is not None
    assert "gap" in pair


def test_delete_protocol_removes_project_and_updates_active(tmp_path):
    proj, _ = make_project(tmp_path)
    p1, d1 = protocols.create_generic_protocol(proj, name="待删除项目", keywords=["词A"])
    p2, d2 = protocols.create_generic_protocol(proj, name="保留项目", keywords=["词B"])
    protocols.set_active_protocol(proj, p1)
    assert protocols.get_active_protocol_path(proj).resolve() == p1.resolve()
    info = protocols.delete_protocol(proj, p1)
    assert info["deleted_dir"] is True
    assert not p1.exists()
    assert not d1.exists()
    assert d2.exists()
    assert protocols.get_active_protocol_path(proj).resolve() == p2.resolve()
    # 基础协议不属于用户项目，不能被删除
    import pytest
    with pytest.raises(ValueError):
        protocols.delete_protocol(proj, proj / "configs" / "research_protocol_v1.yaml")


def test_parse_topic_suggestion_handles_fences_and_dedup():
    text = """```json
{"name": "数字乡村", "definition": "测文本表述密度", "keywords": ["数字乡村", "智慧农业", "数字乡村"],
 "analysis_plan": ["按年份统计", "按地区对比"], "notes": ["规则词表可能漏检"]}
```"""
    sug = parse_topic_suggestion(text)
    assert sug["name"] == "数字乡村"
    assert sug["keywords"] == ["数字乡村", "智慧农业"]
    assert len(sug["analysis_plan"]) == 2
    assert sug["notes"] == "规则词表可能漏检"
