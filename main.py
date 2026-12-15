# -*- coding: utf-8 -*-
"""命令行入口：按研究协议运行全部或单个步骤。"""
import argparse
import sys
from workflows.agent import ResearchWorkflowAgent, STEP_ORDER, STEP_LABELS


def print_result(name, res):
    print(f"\n== {STEP_LABELS.get(name, name)} [{res.get('status')}] ==")
    for o in res.get("outputs", []):
        print("  out:", o)
    for w in res.get("warnings", []):
        print("  warn:", w)
    for e in res.get("errors", []):
        print("  error:", e)
    if res.get("counts"):
        print("  counts:", res["counts"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="政策文本数据生产与分析流水线")
    parser.add_argument("--config", default="configs/research_protocol_v1.yaml", help="研究协议 YAML")
    parser.add_argument("--model-config", default=None, help="预设模型配置 YAML")
    parser.add_argument("--root", default=None, help="项目根目录（默认按协议路径推断）")
    parser.add_argument("--all", action="store_true", help="运行全部步骤")
    parser.add_argument("--step", choices=STEP_ORDER, help="只运行单个步骤")
    args = parser.parse_args(argv)

    agent = ResearchWorkflowAgent(args.config, project_root=args.root, model_config_path=args.model_config)
    if args.step:
        res = agent.run_step(args.step)
        print_result(args.step, res)
        return 0 if res.get("status") != "error" else 1

    summary = agent.run_all()
    for name, res in summary["steps"].items():
        print_result(name, res)
    print("\n== 总体状态:", summary["status"], "==")
    return 0 if summary["status"] != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
