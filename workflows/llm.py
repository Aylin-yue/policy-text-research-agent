# -*- coding: utf-8 -*-
"""可选的 DeepSeek 智能层：生成议题词表建议、解读草稿。不参与确定性核心计算。"""
import json
import os
import re

import requests

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


class LLMError(RuntimeError):
    pass


def get_llm_status(override_key=None):
    key = (override_key or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if override_key and str(override_key).strip():
        source = "会话输入"
    elif os.environ.get("DEEPSEEK_API_KEY"):
        source = "环境变量 DEEPSEEK_API_KEY"
    else:
        source = "未配置"
    base = (os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    model = os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
    return {"configured": bool(key), "model": model, "base_url": base, "source": source}


def chat(messages, api_key=None, base_url=None, model=None, temperature=0.3,
         max_tokens=1500, timeout=90):
    key = (api_key or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        raise LLMError("未配置 DeepSeek API Key：可在界面会话中输入，或设置环境变量 DEEPSEEK_API_KEY")
    base = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    mdl = model or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
    url = base + "/chat/completions"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": mdl, "messages": messages, "temperature": temperature,
                  "max_tokens": max_tokens},
            timeout=timeout,
        )
    except Exception as e:
        raise LLMError(f"大模型接口请求失败：{type(e).__name__}: {e}") from e
    if resp.status_code >= 400:
        try:
            msg = resp.json().get("error", {}).get("message") or resp.text[:300]
        except Exception:
            msg = resp.text[:300]
        raise LLMError(f"大模型接口返回 {resp.status_code}：{msg}")
    try:
        content = resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        raise LLMError(f"无法解析大模型响应：{e}") from e
    return content, mdl


def parse_topic_suggestion(text):
    """从大模型返回文本中解析议题建议 JSON；解析失败抛 LLMError。"""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I)
    t = re.sub(r"\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LLMError("大模型返回内容中未找到 JSON")
    try:
        obj = json.loads(t[start:end + 1])
    except Exception as e:
        raise LLMError(f"议题建议 JSON 解析失败：{e}") from e
    if not isinstance(obj, dict):
        raise LLMError("议题建议 JSON 格式不正确")

    name = str(obj.get("name") or "").strip()
    definition = str(obj.get("definition") or obj.get("question") or "").strip()

    raw_kw = obj.get("keywords") or []
    if isinstance(raw_kw, str):
        raw_kw = re.split(r"[,，、;；\n]+", raw_kw)
    keywords, seen = [], set()
    for item in raw_kw:
        if isinstance(item, dict):
            item = item.get("keyword") or item.get("name") or ""
        k = str(item).strip()
        if k and k.lower() not in seen:
            seen.add(k.lower())
            keywords.append(k)

    plan = obj.get("analysis_plan") or obj.get("analysis") or []
    if isinstance(plan, str):
        plan = [p.strip() for p in plan.splitlines() if p.strip()]
    plan = [str(p).strip() for p in plan if str(p).strip()]
    notes = obj.get("notes") or obj.get("limitations") or ""
    if isinstance(notes, list):
        notes = "；".join(str(n).strip() for n in notes if str(n).strip())
    return {"name": name, "definition": definition, "keywords": keywords,
            "analysis_plan": plan, "notes": str(notes).strip()}


def propose_topic(research_question, sample_text="", api_key=None):
    question = (research_question or "").strip()
    if not question:
        raise LLMError("请先填写研究问题或议题描述")
    sample = (sample_text or "").strip()[:2000]
    system = (
        "你是公共管理与政策文本分析的研究设计助手。你的任务是帮助研究者把一个议题转化为"
        "可计算的文本关键词口径。只输出一个 JSON 对象，不要输出 Markdown 代码块或额外解释。"
    )
    user = f"""研究问题 / 议题描述：
{question}

可选的样本文本片段：
{sample or '（未提供）'}

请输出 JSON，字段如下：
- name: 简短议题名称（不超过 20 字）
- definition: 口径说明（说明测的是文本表述密度，不代表政策绩效或因果）
- keywords: 10—20 个中文关键词或短语数组；去重；优先领域内特有计划/项目/政策表述，避免过于宽泛的通用词；同时覆盖核心词和常见同义表达
- analysis_plan: 3—5 条适合该议题的描述性分析或对比分析建议（不写因果推断）
- notes: 2—3 句口径与局限提示
"""
    content, _ = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        api_key=api_key, temperature=0.3, max_tokens=1400,
    )
    return parse_topic_suggestion(content)


def draft_interpretation(context_markdown, api_key=None):
    ctx = (context_markdown or "").strip()[:7000]
    system = (
        "你是严谨的公共管理研究助理。你只能依据用户提供的统计结果和报告文本进行描述性总结："
        "不得编造数字，不得把统计关联写成因果，不得把 p>=0.05 的结果说成显著，"
        "不得超出数据支持的范围。输出中文 Markdown。"
    )
    user = f"""下面是确定性研究流水线生成的事实材料（协议、描述统计、模型结果等）：
---
{ctx}
---
请输出一份草稿，包含三节：
1. 数据与测量概况（只复述材料中的事实与口径）
2. 主要描述性发现（只写材料能支持的内容）
3. 模型结果与解释边界（如果材料中没有模型结果，就写“本次未配置/未运行面板模型”）
最后列出 2—3 条局限与需要研究者进一步核对的地方。不要给出因果结论。
"""
    content, model = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        api_key=api_key, temperature=0.2, max_tokens=1200,
    )
    return content, model
