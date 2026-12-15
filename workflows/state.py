# -*- coding: utf-8 -*-
"""运行状态记录与过期（stale）判定。

每一步运行结束后把「协议指纹 + 输入签名 + 状态」写入 outputs/run_state.json；
页面加载时重新计算当前的指纹与输入签名，与记录不一致即判定该步骤结果已过期（stale）。
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

from workflows import protocols

STATE_FILE = "run_state.json"


def _root(protocol, root):
    return Path(root).resolve()


def _outputs_dir(protocol, root):
    return _root(protocol, root) / protocol["outputs"]["outputs_dir"]


def _processed_dir(protocol, root):
    return _root(protocol, root) / protocol["outputs"]["processed_dir"]


def _file_sha(path):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_listing(path):
    p = Path(path)
    if not p.is_dir():
        return ""
    items = []
    for f in sorted(p.rglob("*")):
        if f.is_file():
            st = f.stat()
            items.append(f"{f.relative_to(p).as_posix()}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def step_fingerprint(step, protocol):
    """该步骤真正依赖的协议指纹。

    - 语料接入只依赖最短有效字数等接入配置，改关键词不应让它过期；
    - 测量及之后各步依赖完整的词典/清洗/匹配指纹；
    - 导出步骤没有自己的指纹，只随上游过期。
    """
    if step == "ingest_and_validate_corpus":
        payload = {"min_effective_chars": (protocol.get("ingest") or {}).get("min_effective_chars")}
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    if step == "export_research_package":
        return ""
    return protocols.dictionary_fingerprint(protocol)


def input_signature(protocol, root, step):
    """当前输入文件的签名，用于判断上游产物或语料是否变化。"""
    root = Path(root).resolve()
    proc = _processed_dir(protocol, root)
    generic = protocol.get("mode") == "generic"
    panels = ["doc_metrics.csv", "region_year_metrics.csv"] if generic else ["province_year_attention.csv"]
    if step == "ingest_and_validate_corpus":
        corpus = Path((protocol.get("ingest") or {}).get("corpus_dir", ""))
        if not corpus.is_absolute():
            corpus = root / corpus
        return {"corpus": _dir_listing(corpus)}
    if step == "build_attention_dataset":
        return {"corpus_manifest.csv": _file_sha(proc / "corpus_manifest.csv")}
    if step == "merge_external_panel":
        sig = {n: _file_sha(proc / n) for n in panels}
        ext_dir = root / (protocol.get("external_data") or {}).get("dir", "data/external")
        sig["external_dir"] = _dir_listing(ext_dir)
        return sig
    if step == "run_descriptive_analysis":
        return {n: _file_sha(proc / n) for n in panels}
    if step == "run_preregistered_models":
        sig = {n: _file_sha(proc / n) for n in panels}
        sig["analysis_ready_panel.csv"] = _file_sha(proc / "analysis_ready_panel.csv")
        if generic:
            sig["association_predictors.json"] = _file_sha(proc / "association_predictors.json")
        return sig
    if step == "run_robustness_checks":
        return {n: _file_sha(proc / n) for n in
                ["doc_metrics.csv", "region_year_metrics.csv", "topic_evidence.csv"]}
    return {}


def run_state_path(protocol, root):
    return _outputs_dir(protocol, root) / STATE_FILE


def load_run_state(protocol, root):
    p = run_state_path(protocol, root)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("steps"), dict):
                return data
        except Exception:
            pass
    return {"steps": {}}


def save_step_state(protocol, root, step, res, count=None):
    """把单步结果合并进 run_state.json（不覆盖其他步骤的记录）。"""
    p = run_state_path(protocol, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = load_run_state(protocol, root)
    steps = data.setdefault("steps", {})
    steps[step] = {
        "status": res.get("status"),
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "protocol_fingerprint": step_fingerprint(step, protocol),
        "dictionary_fingerprint": protocols.dictionary_fingerprint(protocol),
        "protocol_version": protocol.get("protocol_version", ""),
        "inputs_hash": input_signature(protocol, root, step),
        "warnings": list(res.get("warnings") or []),
        "errors": list(res.get("errors") or []),
        "counts": res.get("counts") or {},
    }
    data["protocol_fingerprint"] = protocols.dictionary_fingerprint(protocol)
    data["protocol_version"] = protocol.get("protocol_version", "")
    data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return steps[step]


def step_states(protocol, root):
    """返回 {step: {state, fresh, stale, stored_status, run_at, reason}}。

    state 取值：not_run / stale / ok / warning / waiting_data / error / skipped。
    任一步骤过期后，其后所有已记录的步骤也视为过期（线性依赖）。
    """
    from workflows.agent import STEP_ORDER

    data = load_run_state(protocol, root)
    stored = data.get("steps", {})
    out = {}
    upstream_stale = False
    for step in STEP_ORDER:
        rec = stored.get(step)
        if not rec:
            out[step] = {"state": "not_run", "fresh": False, "stale": False,
                         "stored_status": None, "run_at": "", "reason": ""}
            continue
        reasons = []
        if rec.get("protocol_fingerprint") != step_fingerprint(step, protocol):
            reasons.append("协议或关键词已变更")
        if rec.get("inputs_hash") != input_signature(protocol, root, step):
            reasons.append("输入语料或上游结果已变化")
        if upstream_stale:
            reasons.append("上游步骤结果已过期")
        if reasons:
            upstream_stale = True
            out[step] = {"state": "stale", "fresh": False, "stale": True,
                         "stored_status": rec.get("status"), "run_at": rec.get("run_at", ""),
                         "reason": "；".join(dict.fromkeys(reasons))}
        else:
            out[step] = {"state": rec.get("status") or "ok", "fresh": True, "stale": False,
                         "stored_status": rec.get("status"), "run_at": rec.get("run_at", ""),
                         "reason": ""}
    return out
