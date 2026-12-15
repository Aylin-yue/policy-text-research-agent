# -*- coding: utf-8 -*-
"""研究协议管理：内置示例协议、通用议题协议创建与激活、版本指纹与历史快照。"""
from datetime import datetime
from pathlib import Path
import copy
import hashlib
import json
import re
import shutil
import yaml

DEFAULT_PROTOCOL_REL = "configs/research_protocol_v1.yaml"
ACTIVE_FILE_REL = "configs/active_protocol.txt"
TOPICS_DIR_REL = "configs/topics"
PROJECTS_DIR_REL = "projects"


def dictionary_fingerprint(protocol):
    """对影响测量结果的配置取指纹：关键词、清洗、匹配、句子切分、最短有效字数。"""
    proto = protocol or {}
    payload = {
        "keywords": [str(k) for k in (proto.get("keywords") or [])],
        "cleaning": proto.get("cleaning", {}),
        "matching": proto.get("matching", {}),
        "sentences": proto.get("sentences", {}),
        "min_effective_chars": (proto.get("ingest") or {}).get("min_effective_chars"),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def refresh_protocol_meta(proto, bump_revision=False):
    """刷新协议元信息；通用协议的 protocol_version 会自动带上修订号与指纹。"""
    if bump_revision:
        proto["protocol_revision"] = int(proto.get("protocol_revision") or 1) + 1
    proto.setdefault("protocol_revision", 1)
    proto["updated_at"] = datetime.now().isoformat(timespec="seconds")
    proto["dictionary_fingerprint"] = dictionary_fingerprint(proto)
    if proto.get("mode") == "generic":
        proto["protocol_version"] = (
            f"v1.0-generic-r{proto['protocol_revision']}-{proto['dictionary_fingerprint'][:8]}")
    return proto


def _history_dir(protocol_path):
    p = Path(protocol_path)
    return p.parent / "history" / p.stem


def archive_protocol_snapshot(protocol_path, old_text):
    """修改协议前，把旧版本另存到 configs/topics/history/<project>/ 下。"""
    p = Path(protocol_path)
    try:
        old = yaml.safe_load(old_text) or {}
    except Exception:
        old = {}
    rev = int(old.get("protocol_revision") or 1)
    fp = old.get("dictionary_fingerprint") or dictionary_fingerprint(old)
    hdir = _history_dir(p)
    hdir.mkdir(parents=True, exist_ok=True)
    snap = hdir / f"rev{rev}_{str(fp)[:8]}.yaml"
    if not snap.exists():
        snap.write_text(old_text, encoding="utf-8")
    return snap


def list_protocol_history(protocol_path):
    hdir = _history_dir(protocol_path)
    if not hdir.is_dir():
        return []
    return sorted(hdir.glob("*.yaml"))


def _root(root):
    return Path(root).resolve()


def load_yaml_file(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _resolve_under_root(root, path):
    p = Path(path)
    if not p.is_absolute():
        p = _root(root) / p
    return p.resolve()


def parse_keywords(text_or_list):
    if isinstance(text_or_list, str):
        parts = re.split(r"[,，、;；\n]+", text_or_list)
    else:
        parts = list(text_or_list or [])
    out, seen = [], set()
    for k in parts:
        k = str(k).strip()
        key = k.lower()
        if k and key not in seen:
            seen.add(key)
            out.append(k)
    return out


def list_protocols(root):
    """返回用户创建的研究项目（不再把内置 AI 示例作为固定项目）。"""
    root = _root(root)
    items = []
    topics_dir = root / TOPICS_DIR_REL
    if topics_dir.exists():
        for p in sorted(topics_dir.glob("*.yaml")):
            try:
                d = load_yaml_file(p)
            except Exception:
                continue
            name = (d.get("topic") or {}).get("name", p.stem)
            short_id = p.stem.replace("topic_", "")
            items.append({"label": f"{name}（{short_id}）", "path": p.resolve(),
                          "mode": d.get("mode", "generic")})
    return items


def get_active_protocol_path(root):
    root = _root(root)
    active_file = root / ACTIVE_FILE_REL
    if active_file.exists():
        rel = active_file.read_text(encoding="utf-8").strip()
        if rel:
            p = _resolve_under_root(root, rel)
            try:
                p.relative_to(root)
            except ValueError:
                p = None
            if p is not None and p.is_file():
                return p
    items = list_protocols(root)
    return items[0]["path"] if items else None


def set_active_protocol(root, path):
    root = _root(root)
    p = _resolve_under_root(root, path)
    p.relative_to(root)
    active_file = root / ACTIVE_FILE_REL
    active_file.parent.mkdir(parents=True, exist_ok=True)
    active_file.write_text(p.relative_to(root).as_posix(), encoding="utf-8")


def create_generic_protocol(root, name, research_question="", keywords=None, corpus_dir=None,
                            definition="", min_effective_chars=100, keyword_source="manual",
                            keyword_source_note="", hypotheses=""):
    root = _root(root)
    name = (name or "").strip()
    kws = parse_keywords(keywords)
    if not name:
        raise ValueError("议题名称不能为空")
    if not kws:
        raise ValueError("请至少提供一个关键词（可手工填写，或让 AI 提议后人工确认）")
    base_path = root / DEFAULT_PROTOCOL_REL
    base = load_yaml_file(base_path) if base_path.exists() else {}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_id = f"topic_{timestamp}"
    i = 1
    while (root / PROJECTS_DIR_REL / project_id).exists():
        i += 1
        project_id = f"topic_{timestamp}_{i}"
    project_rel = f"{PROJECTS_DIR_REL}/{project_id}"
    project_dir = root / project_rel
    for sub in ("corpus", "data/processed", "data/external", "outputs/figures"):
        (project_dir / sub).mkdir(parents=True, exist_ok=True)

    if corpus_dir:
        corpus_value = str(corpus_dir).replace("\\", "/")
    else:
        corpus_value = f"{project_rel}/corpus"

    source_labels = {
        "manual": "研究者手工输入",
        "reference_dict": "研究者从参考词表填入并修改",
        "llm_suggestion": "大模型建议，经研究者人工确认",
    }
    kw_source = keyword_source if keyword_source in source_labels else "manual"
    source_text = source_labels[kw_source]
    if keyword_source_note:
        source_text += f"（{keyword_source_note}）"

    topic = {
        "name": name,
        "definition": (definition or research_question or "").strip(),
        "research_question": (research_question or "").strip(),
        "hypotheses": (hypotheses or "").strip(),
        "dictionary_source": source_text,
        "keyword_source": kw_source,
        "keyword_source_note": keyword_source_note or "",
        "keywords_confirmed_at": datetime.now().isoformat(timespec="seconds"),
    }
    proto = {
        "protocol_version": "v1.0-generic",
        "protocol_name": f"通用政策文本主题分析协议：{name}",
        "created_at": datetime.now().strftime("%Y-%m-%d"),
        "mode": "generic",
        "topic": topic,
        "keywords": kws,
        "research_scope": {"year_start": None, "year_end": None, "provinces": [], "central_region": "国务院"},
        "cleaning": copy.deepcopy(base.get("cleaning", {})),
        "matching": copy.deepcopy(base.get("matching", {})),
        "sentences": copy.deepcopy(base.get("sentences", {})),
        "metrics": {
            "primary": {"name": "topic_per_10k",
                        "formula": "keyword_hits / effective_char_count * 10000",
                        "rounding": 4},
            "supplementary": {
                "keyword_hits": "主题关键词命中总次数（最长匹配、非重叠）",
                "mentioned": "1 if keyword_hits > 0 else 0",
                "sentence_count": "切分后的非空句子数",
                "topic_sentence_count": "命中至少一个关键词的句子数",
                "topic_sentence_share": "topic_sentence_count / sentence_count",
            },
        },
        "ingest": {
            "corpus_dir": corpus_value,
            "file_patterns": ["*.md", "*.txt", "*.docx", "*.csv"],
            "min_effective_chars": int(min_effective_chars),
        },
        "external_data": {
            "dir": f"{project_rel}/data/external",
            "required_columns": ["province", "year"],
            "file_patterns": ["*.csv", "*.xlsx"],
            "merge_keys": ["province", "year"],
        },
        "outputs": {
            "processed_dir": f"{project_rel}/data/processed",
            "outputs_dir": f"{project_rel}/outputs",
        },
    }
    refresh_protocol_meta(proto, bump_revision=False)
    topics_dir = root / TOPICS_DIR_REL
    topics_dir.mkdir(parents=True, exist_ok=True)
    proto_path = topics_dir / f"{project_id}.yaml"
    proto_path.write_text(yaml.safe_dump(proto, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return proto_path, project_dir


def update_keywords(protocol_path, keywords):
    p = Path(protocol_path)
    kws = parse_keywords(keywords)
    if not kws:
        raise ValueError("关键词不能为空")
    old_text = p.read_text(encoding="utf-8")
    d = yaml.safe_load(old_text) or {}
    if list(d.get("keywords") or []) == kws:
        return kws
    archive_protocol_snapshot(p, old_text)
    d["keywords"] = kws
    topic = d.setdefault("topic", {})
    topic["dictionary_source"] = "研究者修改关键词（手工）"
    topic["keyword_source"] = "manual"
    topic["keywords_confirmed_at"] = datetime.now().isoformat(timespec="seconds")
    refresh_protocol_meta(d, bump_revision=True)
    p.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return kws


def update_research_question(protocol_path, research_question="", definition="", hypotheses=None):
    p = Path(protocol_path)
    old_text = p.read_text(encoding="utf-8")
    d = yaml.safe_load(old_text) or {}
    topic = d.setdefault("topic", {})
    changed = False
    if research_question is not None and topic.get("research_question", "") != str(research_question).strip():
        topic["research_question"] = str(research_question).strip()
        changed = True
    if definition is not None and topic.get("definition", "") != str(definition).strip():
        topic["definition"] = str(definition).strip()
        changed = True
    if hypotheses is not None and topic.get("hypotheses", "") != str(hypotheses).strip():
        topic["hypotheses"] = str(hypotheses).strip()
        changed = True
    if not changed:
        return
    archive_protocol_snapshot(p, old_text)
    refresh_protocol_meta(d, bump_revision=True)
    p.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")


def delete_protocol(root, protocol_path):
    """删除用户创建的研究项目：配置、项目目录及激活状态；不会触碰 resources 等内置资料。"""
    root = _root(root)
    p = _resolve_under_root(root, protocol_path)
    topics_root = (root / TOPICS_DIR_REL).resolve()
    try:
        p.relative_to(topics_root)
    except ValueError:
        raise ValueError("只能删除用户创建的研究项目")
    if not p.is_file():
        raise FileNotFoundError(f"项目配置不存在：{p.name}")
    d = load_yaml_file(p)
    name = (d.get("topic") or {}).get("name", p.stem)

    project_dir = None
    outputs_rel = (d.get("outputs") or {}).get("outputs_dir", "")
    if outputs_rel:
        op = _resolve_under_root(root, outputs_rel)
        cand = op.parent.resolve()
        projects_root = (root / PROJECTS_DIR_REL).resolve()
        try:
            rel = cand.relative_to(projects_root)
            if str(rel) not in ("", "."):
                project_dir = cand
        except ValueError:
            project_dir = None

    was_active = get_active_protocol_path(root) == p.resolve()
    p.unlink()
    hdir = _history_dir(p)
    if hdir.exists() and hdir.is_dir():
        shutil.rmtree(hdir)
    deleted_dir = False
    if project_dir is not None and project_dir.exists():
        shutil.rmtree(project_dir)
        deleted_dir = True

    if was_active:
        remaining = list_protocols(root)
        if remaining:
            set_active_protocol(root, remaining[0]["path"])
        else:
            active_file = root / ACTIVE_FILE_REL
            if active_file.exists():
                active_file.unlink()
    return {"name": name, "protocol": p, "project_dir": project_dir, "deleted_dir": deleted_dir}
