# -*- coding: utf-8 -*-
import pandas as pd
from conftest import make_project

from workflows.agent import ResearchWorkflowAgent
from workflows.ingest import normalize_region


def test_province_normalization():
    assert normalize_region("北京") == "北京市"
    assert normalize_region("北京市") == "北京市"
    assert normalize_region("内蒙古") == "内蒙古自治区"
    assert normalize_region("广西壮族自治区") == "广西壮族自治区"
    assert normalize_region("宁夏") == "宁夏回族自治区"
    assert normalize_region("国务院") == "国务院"
    assert normalize_region("示例省") is None


def test_ingest_detects_anomalies(tmp_path):
    reports = {
        "2020_北京市.md": "# 报告\n\n推动人工智能和大模型发展，加快算力建设，促进产业创新。",
        "2020_北京.md": "# 报告\n\n北京另一份重复报告：人工智能与算力发展。",
        "2020_上海市.md": "太短",
        "2020_示例省.txt": "未知地区的报告内容，包含人工智能与算力，用于测试异常。",
        "2020_天津市.md": "天津市不在本测试协议的研究范围内，但包含人工智能内容，测试范围外标记。",
        "2020_国务院.md": "国务院报告：推动人工智能发展，加强算力布局。",
        "2021_北京市.md": "年份超出本测试协议范围，包含人工智能内容，用于测试年份越界。",
    }
    proj, proto = make_project(tmp_path, provinces=("北京市", "上海市"), years=(2020,),
                               reports=reports)
    agent = ResearchWorkflowAgent(proto, project_root=proj)
    res = agent.run_step("ingest_and_validate_corpus")
    assert res["status"] in ("ok", "warning")
    m = pd.read_csv(proj / "data/processed/corpus_manifest.csv", dtype=str, keep_default_na=False)
    issues = set(m["issue_type"].tolist())
    assert "duplicate_region_year" in issues
    assert "too_short" in issues
    assert "region_unknown" in issues
    assert "region_out_of_scope" in issues
    assert "year_out_of_scope" in issues
    assert "missing_year" in issues
    inc = m[(m["region"] == "北京市") & (m["include_status"] == "included")]
    assert len(inc) == 1
    dup = m[m["include_status"] == "excluded_duplicate"]
    assert len(dup) == 1
    # 上海市 2020 因 too_short 无效，应登记为 missing
    miss = m[(m["region"] == "上海市") & (m["year"] == "2020") & (m["include_status"] == "missing")]
    assert len(miss) == 1
    # 国务院单独标记
    cen = m[(m["region"] == "国务院") & (m["include_status"] == "excluded_central")]
    assert len(cen) == 1
    assert (proj / "outputs/coverage_matrix.csv").exists()
    assert (proj / "outputs/data_quality_report.md").exists()
    assert (proj / "outputs/manual_review.csv").exists()
