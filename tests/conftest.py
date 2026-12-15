# -*- coding: utf-8 -*-
import copy
import sys
from pathlib import Path
import yaml
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_PROTOCOL = yaml.safe_load((ROOT / "configs" / "research_protocol_v1.yaml").read_text(encoding="utf-8"))
BASE_MODELS = yaml.safe_load((ROOT / "configs" / "preregistered_models_v1.yaml").read_text(encoding="utf-8"))


def default_reports(provinces, years):
    reports = {}
    for y in years:
        for p in provinces:
            reports[f"{y}_{p}.md"] = (
                f"# 报告\n\n{y}年{p}政府工作报告：推动人工智能和大模型发展，"
                "加快算力基础设施建设，促进产业创新与高质量发展。")
        reports[f"{y}_国务院.md"] = f"# 报告\n\n{y}年国务院政府工作报告：推动人工智能发展，加强算力布局。"
    return reports


def make_project(tmp_path, provinces=("北京市", "上海市"), years=(2020, 2021),
                 keywords=("人工智能", "大模型", "算力"), reports=None, models=None,
                 min_chars=10):
    proj = Path(tmp_path)
    for d in ["configs", "data/processed", "data/external", "outputs", "corpus"]:
        (proj / d).mkdir(parents=True, exist_ok=True)
    proto = copy.deepcopy(BASE_PROTOCOL)
    proto["protocol_version"] = "test-v1"
    proto["research_scope"]["year_start"] = min(years)
    proto["research_scope"]["year_end"] = max(years)
    proto["research_scope"]["provinces"] = list(provinces)
    proto["research_scope"]["province_count"] = len(provinces)
    proto["keywords"] = list(keywords)
    proto["ingest"]["corpus_dir"] = str(proj / "corpus")
    proto["ingest"]["min_effective_chars"] = min_chars
    proto["external_data"]["dir"] = "data/external"
    proto["outputs"]["processed_dir"] = "data/processed"
    proto["outputs"]["outputs_dir"] = "outputs"
    proto_path = proj / "configs" / "research_protocol_v1.yaml"
    proto_path.write_text(yaml.safe_dump(proto, allow_unicode=True, sort_keys=False), encoding="utf-8")
    model_cfg = copy.deepcopy(BASE_MODELS)
    if models is not None:
        model_cfg["models"] = models
    (proj / "configs" / "preregistered_models_v1.yaml").write_text(
        yaml.safe_dump(model_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    if reports is None:
        reports = default_reports(provinces, years)
    for name, text in reports.items():
        (proj / "corpus" / name).write_text(text, encoding="utf-8")
    return proj, proto_path


def add_report(proj, name, text):
    (Path(proj) / "corpus" / name).write_text(text, encoding="utf-8")


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path)
