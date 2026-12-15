# 旧项目盘点与迁移计划

## 一、盘点到的旧文件（已整体移入 `legacy/`，未删除）

| 旧文件/目录 | 旧功能 | 处理 |
|---|---|---|
| `topic_engine.py` | 多议题、多口径测量审计引擎 | 停用，移入 `legacy/` |
| `web_audit.py` | 多口径审计交互网页（8770） | 停用，移入 `legacy/` |
| `make_audit_html.py` | 多口径审计静态报告 | 停用，移入 `legacy/` |
| `audit.py` | 批量跑审计并生成 HTML | 停用，移入 `legacy/`（新 `main.py` 替代） |
| `config.py` / `pipeline.py` | 旧词典、旧清洗/切段辅助 | 停用，移入 `legacy/`；清洗思路在新 `workflows/cleaning.py` 中重写并明确规则 |
| `topics/ai_policy.json`、`topics/digital_rural.json` | 议题包（AI / 数字乡村） | 移入 `legacy/topics/`；**仅复用 `ai_policy.json` 的“窄”边界词典**到新协议 |
| `outputs/`（旧） | 旧审计矩阵、DID、任务化、HTML 报告等 | 移入 `legacy/outputs_old/` 保留参考 |
| `使用说明_测量审计Agent.md` | 旧版使用说明 | 移入 `legacy/`；新说明为根目录 `README.md` |
| `启动审计Agent.bat`、`运行审计.bat`、`打开审计报告.bat` | 旧版启动器 | 移入 `legacy/`；新启动器为 `启动研究Agent.bat` 等 |

## 二、复用的内容

1. **真实语料**：`../数据处理/reports` 下 352 份 `.md` 政府工作报告（31 个省级单位 × 11 年 + 国务院 × 11 年），未复制、未改写；通过 `configs/research_protocol_v1.yaml` 的 `ingest.corpus_dir` 引用。
2. **窄边界词典**：沿用 `legacy/topics/ai_policy.json` 中 `boundaries.窄` 的 15 个关键词（人工智能、人工智能+、新一代人工智能、生成式人工智能、大模型、生成式AI、ChatGPT、深度学习、机器学习、智能算力、算力、算法、智能芯片、AI芯片、类脑智能），写入 `configs/research_protocol_v1.yaml`，不擅自扩词。
3. **清洗思路**：沿用“去 YAML 头、去 Markdown/链接/URL/空白”的思路，但在新协议中明确：有效正文字数只计 Unicode 字母/汉字/数字，匹配采用 NFKC + 小写 + 最长匹配非重叠计数，并配套测试。
4. **旧版产物**仍在 `legacy/outputs_old/`，仅作参考，不参与新流水线。

## 三、停用/降级的内容

- 首页“12 种口径比较”“最大增量年份是否变化”“Top5 重合”等测量审计展示；
- 多口径导致结论不同的叙事；
- DID（东数西算）与任何空间计量；
- 数字乡村议题包与“任意议题通用”宣传；
- 任务化（原则表态/目标任务/具体任务）语义分类；
- 旧聊天式网页、DeepSeek/LLM 调用（本项目不调用大模型、不联网、不需要 API Key）。

## 四、新增内容

| 新文件 | 作用 |
|---|---|
| `configs/research_protocol_v1.yaml` | 固定研究协议：范围、词典、清洗、有效字数、匹配、主/补充指标、语料路径、输出路径 |
| `configs/preregistered_models_v1.yaml` | 预设面板模型：结果变量、自变量、固定效应、聚类方式（不按显著性挑模型） |
| `workflows/cleaning.py` | 确定性清洗、有效字数、关键词匹配、句子切分 |
| `workflows/ingest.py` | 语料接入、省份标准化、重复/异常/缺年检查、清单与质量报告 |
| `workflows/attention.py` | 按协议生成省份—年份注意力面板、国务院单独表、关键词证据表 |
| `workflows/external.py` | 外部 csv/xlsx 导入、主键检查、变量概况、面板融合与未匹配报告 |
| `workflows/analysis.py` | 描述统计、静态图、statsmodels 预设面板模型 |
| `workflows/export.py` | 可复现研究包目录 + 固定时间戳 ZIP + 研究总结模板 |
| `workflows/agent.py` | 确定性 `ResearchWorkflowAgent` 编排器（非 LLM Agent） |
| `main.py` | 命令行入口（`--all` / `--step`） |
| `app.py` + `launch_ui.py` | Streamlit 界面与端口自适应启动 |
| `tests/` | pytest 测试与微型测试语料（仅测试用，不混入真实结果） |
| `README.md` | 新系统说明 |
| `requirements.txt` | 依赖清单 |
| `启动研究Agent.bat`、`运行研究流水线.bat`、`运行测试.bat` | Windows 启动器 |

## 五、数据与真实性

- 真实语料为 352 份 `.md` 报告（2015–2025，31 省级单位 + 国务院）；原模板/异常文件 `2024_示例省.txt` 已移出至 `legacy/archived_corpus/`，不进入新系统语料。
- 外部统计数据已提供官方来源文件 `data/external/provincial_stats_2015_2025.csv`（31 省份 × 2015—2025 年，来源见 `data/external/数据来源与口径说明.md`）；未插值、未填 0、未伪造。
- 旧版 `legacy/outputs_old` 中的结果不再作为新系统的输出；新输出写入 `data/processed/` 与 `outputs/`。
