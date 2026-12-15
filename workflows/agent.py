# -*- coding: utf-8 -*-
"""确定性的研究流程编排器：组织工具、检查前置条件、记录状态与证据（不调用大模型）。"""
import json
from datetime import datetime
from pathlib import Path
import yaml

from workflows import ingest, attention, external, analysis, export, generic, state, robustness

STEP_ORDER = ["ingest_and_validate_corpus", "build_attention_dataset", "merge_external_panel",
              "run_descriptive_analysis", "run_preregistered_models", "run_robustness_checks",
              "export_research_package"]

STEP_LABELS = {
    "ingest_and_validate_corpus": "语料接入与质量检查",
    "build_attention_dataset": "主题测量与证据生成",
    "merge_external_panel": "外部统计数据融合",
    "run_descriptive_analysis": "描述统计与图",
    "run_preregistered_models": "关联因素分析 / 预设面板模型",
    "run_robustness_checks": "稳健性检查（多口径 / 留一关键词 / 替代词典）",
    "export_research_package": "导出可复现研究包",
}


class ResearchWorkflowAgent:
    """按固定研究协议执行确定性工具的工作流编排器；不是 LLM Agent。"""

    def __init__(self, protocol_path="configs/research_protocol_v1.yaml", project_root=None,
                 model_config_path=None):
        self.protocol_path = Path(protocol_path)
        if not self.protocol_path.is_absolute():
            self.protocol_path = Path.cwd() / self.protocol_path
        self.protocol_path = self.protocol_path.resolve()
        if project_root is None:
            if self.protocol_path.parent.name == "configs":
                project_root = self.protocol_path.parent.parent
            else:
                project_root = Path.cwd()
        self.project_root = Path(project_root).resolve()
        self.protocol = yaml.safe_load(self.protocol_path.read_text(encoding="utf-8"))
        if model_config_path is None:
            model_config_path = self.project_root / "configs" / "preregistered_models_v1.yaml"
        self.model_config_path = Path(model_config_path)
        if not self.model_config_path.is_absolute():
            self.model_config_path = self.project_root / self.model_config_path
        self.results = {}

    @property
    def is_generic(self):
        return self.protocol.get("mode") == "generic"

    # ---- 单个工具 ----
    def ingest_and_validate_corpus(self):
        if self.is_generic:
            return generic.run_generic_ingest(self.protocol, self.project_root)
        return ingest.run_ingest(self.protocol, self.project_root)

    def build_attention_dataset(self):
        if self.is_generic:
            return generic.run_generic_metrics(self.protocol, self.project_root)
        return attention.run_attention(self.protocol, self.project_root)

    def merge_external_panel(self):
        if self.is_generic:
            return generic.run_generic_external(self.protocol, self.project_root)
        return external.run_external_merge(self.protocol, self.project_root)

    def run_descriptive_analysis(self):
        if self.is_generic:
            return generic.run_generic_descriptive(self.protocol, self.project_root)
        return analysis.run_descriptive(self.protocol, self.project_root)

    def run_preregistered_models(self):
        if self.is_generic:
            return generic.run_generic_association(self.protocol, self.project_root)
        return analysis.run_models(self.protocol, self.model_config_path, self.project_root)

    def run_robustness_checks(self):
        if self.is_generic:
            return robustness.run_robustness(self.protocol, self.project_root)
        return {"status": "skipped", "inputs": [], "outputs": [],
                "warnings": ["固定协议模式暂不运行稳健性检查（仅通用议题模式支持）"],
                "errors": [], "can_continue": True}

    def export_research_package(self):
        return export.run_export(self.protocol, self.project_root,
                                 protocol_path=getattr(self, "protocol_path", None))

    def _relative_text(self, value):
        """日志与报告不保留本机绝对路径（避免暴露用户名等本地信息）。"""
        if isinstance(value, str):
            try:
                p = Path(value)
                if p.is_absolute():
                    try:
                        return p.resolve().relative_to(self.project_root).as_posix()
                    except ValueError:
                        return p.name
            except Exception:
                pass
            return value
        if isinstance(value, list):
            return [self._relative_text(v) for v in value]
        if isinstance(value, dict):
            return {k: self._relative_text(v) for k, v in value.items()}
        return value

    def _save_log(self):
        outputs_dir = self.project_root / self.protocol["outputs"]["outputs_dir"]
        outputs_dir.mkdir(parents=True, exist_ok=True)
        try:
            protocol_rel = self.protocol_path.resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            protocol_rel = self.protocol_path.name
        log_path = outputs_dir / "run_log.json"
        old_steps = {}
        if log_path.exists():
            try:
                old_steps = json.loads(log_path.read_text(encoding="utf-8")).get("steps") or {}
            except Exception:
                old_steps = {}
        merged_steps = dict(old_steps)
        merged_steps.update(self._relative_text(self.results))
        log = {
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "protocol_path": protocol_rel,
            "protocol_version": self.protocol.get("protocol_version"),
            "project_root": ".",
            "steps": merged_steps,
        }
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    def run_step(self, step_name):
        if step_name not in STEP_ORDER:
            return {"status": "error", "inputs": [], "outputs": [],
                    "warnings": [], "errors": [f"未知步骤：{step_name}"], "can_continue": False}
        fn = getattr(self, step_name)
        try:
            res = fn()
        except Exception as e:
            res = {"status": "error", "inputs": [], "outputs": [], "warnings": [],
                   "errors": [f"{type(e).__name__}: {e}"], "can_continue": False}
        self.results[step_name] = res
        try:
            state.save_step_state(self.protocol, self.project_root, step_name, res)
        except Exception:
            pass  # 状态记录失败不影响主流程
        self._save_log()
        return res

    def run_all(self, start_from=None, progress_cb=None):
        steps = STEP_ORDER
        if start_from in STEP_ORDER:
            steps = STEP_ORDER[STEP_ORDER.index(start_from):]
        self.results = {}
        prereq_ok = True
        for step in steps:
            if not prereq_ok:
                res = {"status": "skipped", "inputs": [], "outputs": [],
                       "warnings": ["前置步骤未通过，跳过"], "errors": [], "can_continue": False}
                self.results[step] = res
                try:
                    state.save_step_state(self.protocol, self.project_root, step, res)
                except Exception:
                    pass
                if progress_cb:
                    try:
                        progress_cb(step, res)
                    except Exception:
                        pass
                continue
            res = self.run_step(step)
            # 外部数据缺失、模型等待数据不算阻断；只有 error 才阻断
            if res.get("status") == "error":
                prereq_ok = False
            if progress_cb:
                try:
                    progress_cb(step, res)
                except Exception:
                    pass
        self._save_log()
        statuses = {k: v.get("status") for k, v in self.results.items()}
        if any(s == "error" for s in statuses.values()):
            overall = "error"
        elif any(s in ("warning", "waiting_data") for s in statuses.values()):
            overall = "warning"
        else:
            overall = "ok"
        return {"status": overall, "steps": self.results, "step_statuses": statuses}

    def read_run_log(self):
        p = self.project_root / self.protocol["outputs"]["outputs_dir"] / "run_log.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None
