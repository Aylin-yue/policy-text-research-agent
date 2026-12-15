# 政策文本研究 Agent（通用外壳版）

> 面向公共管理实证研究的政策文本分析 Agent：**纯外壳 + 常用资料库 + 确定性计算内核 + 可选 DeepSeek 智能层**。
> 不预置任何研究问题、议题模板或案例；用户在页面上现场新建研究、导入政策文本、输入研究问题与关键词，再导入 GDP 等外部数据，完成测量、地区对比、探索性关联分析、证据回溯与导出。

## 1. 它能做什么

```
新建研究（研究问题 + 关键词 + 导入政策文本）
→ 语料质量检查（自动识别年份/地区，中央/上级文本单列）
→ 文档级主题注意力测量（每万字密度、是否提及、议题句占比）+ 关键词证据
→ 导入外部数据（GDP、财政、研发等 CSV/XLSX）并按地区+年份融合
→ 描述统计与地区/年份对比（趋势、排名、热力图）
→ 探索性关联因素分析（相关 + 双向固定效应回归，不代表因果）
→ 原文证据回溯
→ 导出可复现研究包
```

常用资料库（只提供原始资料/参考词表，不是案例模板）：
- 内置语料：省级政府工作报告（31 省 + 国务院，2015—2025，352 份）
- 内置数据：省域宏观统计（GDP、R&D 强度、人均财政收入等，31 省 × 2015—2025，341 行）
- 参考词表：AI 政策、数字乡村的窄/中/宽口径词表（可一键填入后再修改）

`AI 政策注意力` 不再作为内置项目或固定页面出现；同级目录下的 `AI政策注意力案例演示数据/` 仅用于现场导入演示。

## 2. 明确边界

- **确定性内核**始终不联网、不调用大模型：指标计算、外部融合、相关/回归、证据回溯和导出都由本地规则代码完成。
- **智能层（可选）**使用 DeepSeek：仅用于①根据研究问题提议议题与关键词（需人工确认后写入协议）；②根据确定性结果起草解读草稿。不配置 Key 时全部功能可用（规则模式）。
- 主指标是规则基线文本测量，**尚未完成人工金标准验证**；测量的是文本表述，不是政策绩效或因果效应。
- 不包含 DID、空间计量、多智能体；旧版功能已移入 `legacy/` 保留。
- 外部统计数据缺失时不伪造、不插值、不填 0；对应步骤显示“等待数据”。
- 关联分析只解释为探索性统计关联，不自动写为因果效应。

## 3. 快速开始

环境：Windows + Python 3.10+（当前实测 Python 3.14.6；依赖见 `requirements.txt`）。

```bash
python -m pip install -r requirements.txt
```

- **双击 `启动研究Agent.bat`**：启动 Streamlit 界面（默认 8770，端口占用会自动尝试 8771–8784）。
- **双击 `运行研究流水线.bat`**：命令行运行全部步骤并生成研究包。
- **双击 `运行测试.bat`**：运行 pytest。
- 命令行：

```bash
python main.py --config configs/research_protocol_v1.yaml --all
python main.py --config configs/research_protocol_v1.yaml --step ingest_and_validate_corpus
```

## 3.1 通用外壳与可选智能层

- **页面结构**：左侧只有“我的研究 / 常用资料库”两个入口。项目页面收敛为 5 个（按流程顺序）：**数据生产 / 外部与关联 / 研究概览 / 原文证据 / 设置与导出**。研究概览作为全部流程后的结论输出：4 个关键数字磁贴 + 自动生成的“核心发现”（时间差异 / 空间格局 / 差异因素线索 / 最突出两省对比）+ 四个报告分区（时间差异 / 空间格局 / 差异因素 / 两省对比），详细解读与表格默认折叠；“数据生产”把语料检查与文本测量合并为两步；“外部与关联”把外部数据融合、差异分析与稳健性检查合并为三步；“设置与导出”为两张主卡片（运行全部流程 + 导出研究包，流程进度以淡色小字贴在运行按钮下方），研究设置、项目列表与删除折叠在下方。
- **新建研究**：填写研究问题、议题名称、关键词（可手工填写，或从参考词表填入后修改，或配置 DeepSeek 后让其提议、经人工确认再填入）；语料来源支持：
  - 上传 `.md/.txt/.docx/.csv` 文件（CSV 每行一篇，文本列名可用 `text/content/正文`，可选 `region/province`、`year` 列）；
  - 填写本地目录（仅本地模式；云端演示模式不提供该入口）；
  - 使用内置语料库（政府工作报告 2015—2025，352 份）。
  每个新项目配置写入 `configs/topics/topic_*.yaml`（修改关键词时旧版本自动快照到 `configs/topics/history/<项目>/`），数据与输出写入 `projects/topic_*/`，互不覆盖。协议带 `protocol_revision`、`dictionary_fingerprint`，通用协议的 `protocol_version` 自动包含修订号与指纹。
- **外部数据与差异分析**：
  - 可上传外部 CSV/XLSX，或一键复制内置省域宏观统计到当前项目；
  - 自动按 `region/province + year` 融合到地区—年份面板，缺失不插值不填 0；
  - 描述统计按年份分别展示；地区比较通过年份选择器只在同一年内排序，不把不同年份合并；
  - 可选择外部变量运行“差异因素分析”：分年度相关（每年单独计算）以及（数据支持时）地区+年份固定效应、按地区聚类的探索性回归，明确标注“不代表因果”；
  - 研究结论页按“各省重视程度（同年比较）→ 整体分布与时间变化 → 单个省份时间变化 → 差异因素线索”展示，浅蓝色卡片突出结论文本。
- **DeepSeek 智能层（可选）**：在左侧“智能层（可选）”展开区输入 DeepSeek 的 Key（仅保存在本次浏览器会话，不写入磁盘），或设置环境变量：

```powershell
$env:DEEPSEEK_API_KEY="你的 Key"
# 可选：$env:DEEPSEEK_BASE_URL / $env:DEEPSEEK_MODEL（默认 https://api.deepseek.com / deepseek-chat）
```

  可用于“新建研究”的 AI 提议关键词（需勾选人工确认后才能填入表单，来源会记入协议）和“差异分析”页的解读草稿（`ai_interpretation.md`，仅作起稿参考，写入时会标注生成时的协议版本）。
- **稳健性检查（新增，随全流程自动运行）**：在 `run_robustness_checks` 步骤输出 `robustness_report.md` 等——替代指标一致性（议题句占比 / 原始字符分母 / 提及文档占比）、留一关键词敏感性（逐个剔除关键词后的 Spearman 排名相关）、替代词典敏感性（与当前关键词 Jaccard≥0.15 的内置参考词表重新测量）、分布与报告长度诊断。
- **人工金标准验证（新增，可选）**：“数据生产 → 测量验证”可分层抽取文档生成标注表，人工填写 `human_is_topic`（1/0）后上传，计算准确率、精确率、召回率、F1 与 Cohen's Kappa，输出 `validation_report.md` 与不一致样本清单。
- **预注册假设与规范化回归报告**：新建研究和研究设置可填写“研究假设”，写入协议并随研究包 README 与总结模板导出；关联分析额外输出 `association_fit.json`（N、地区数、年份数、剔除行数、R²、标准误类型），结论卡显示 95%CI、样本信息与多重比较提示。
- **流程状态与过期（stale）**：项目页顶部有流程条，显示每步状态（未运行 / 已完成 / 有提示 / 等待数据 / 出错 / 已过期）；每步运行结果与协议指纹、输入签名记录在 `outputs/run_state.json`。修改关键词、更换语料或上游结果变化后，相关步骤会标记为“已过期”，页面给出黄色提示，此时导出会在研究包内附带 `STALE_WARNING.md`。
- **云端演示模式与会话隔离**：当检测到 Streamlit Community Cloud（设置 `STREAMLIT_CLOUD` / `STREAMLIT_SHARING_MODE`，或应用位于 `/mount/src` 下；也可用 `POLICY_AGENT_MODE=cloud/local` 显式指定）时，所有可写数据（项目配置、上传语料、外部数据、结果）都保存在每个浏览器会话独立的临时目录中，不同访问者互不可见、互不覆盖；侧边栏固定提示“云端演示模式：数据不会永久保存，请及时下载研究包”。本地模式（`POLICY_AGENT_MODE=local` 或默认）行为不变。
- **外部数据规则**：同文件内 `region-year` 重复且变量值不一致时阻断融合并提示修正（值一致的重复自动去重并警告）；多个外部文件同名列以后读入者为 `*_dup` 后缀保留，不参与关联分析；已导入的外部文件可在“外部数据”页删除。
- **原文证据**：证据表记录 `sentence_matches`（命中句子总数）与 `is_truncated`（是否只保存了前 10 句）；证据句与词频共用同一个最长匹配正则；可从“研究结果 → 地区差异”选择地区—年份跳转到原文证据并自动带入筛选条件。
- **常用资料库**：查看内置政府工作报告语料、下载/复制内置省域宏观统计、查看参考词表；只提供原始资料，不预置研究流程或案例。

## 4. 固定研究协议

协议文件：`configs/research_protocol_v1.yaml`（协议版本 `v1.0`）。

- **词典来源**：沿用旧项目 `legacy/topics/ai_policy.json` 中“窄”边界词典（15 个 AI 核心词），不擅自扩词。
- **清洗**：去除 YAML 头部、代码块、Markdown 链接/图片、URL、HTML 标签、Markdown 符号、行首项目符号与空白。
- **有效正文字数**：清洗后文本中 Unicode 字母、汉字、数字字符（`str.isalnum()`）的数量；不计标点、空白、Markdown 符号、URL、HTML 标签。
- **关键词匹配**：NFKC 全半角归一化 + 小写化；按最长匹配排序的正则做**非重叠**计数（“人工智能+”不会重复计“人工智能”）。
- **主指标**：

```
attention_per_10k = keyword_hits / effective_char_count * 10000
```

- **补充指标**：`keyword_hits`、`mentioned`、`sentence_count`、`topic_sentence_count`、`topic_sentence_share`。
- **句子切分**：按 `。！？；;!?` 切分，保留非空句子。
- **国务院**：单独保存到 `data/processed/central_attention.csv`，不进入省级面板排名与回归。
- **缺失**：缺失语料不填 0；登记为 `missing`；有效文本零命中才记为 0。

## 5. 语料检查

支持 `.md`、`.txt`、`.docx`（Python 3.11+ 环境），自动生成：

- `data/processed/corpus_manifest.csv`：`doc_id, region, year, file_name, relative_path, file_sha256, parser, raw_char_count, effective_char_count, parse_status, include_status, issue_type, issue_message`
- `outputs/data_quality_report.md`
- `outputs/manual_review.csv`（异常/人工处理清单）
- `outputs/coverage_matrix.csv`

检查项：年份/地区无法识别、同一地区—年份重复、内容哈希重复、空文本/异常短、年份越界、地区不在范围、疑似缺年、国务院单独标记。

省份名称统一标准化（如 北京→北京市、内蒙古→内蒙古自治区、广西→广西壮族自治区）；地区/年份不明确时不猜测，进入人工处理清单。

## 6. 研究数据与证据

- `data/processed/province_year_attention.csv`：省份—年份面板（31 个省级单位，缺失不填 0）
- `data/processed/central_attention.csv`：国务院文本（单独保存）
- `data/processed/keyword_evidence.csv`：每个“文档×关键词”的命中次数、命中句子、文件名、文档哈希、协议版本；界面可按地区/年份/关键词回溯公式、命中词与原文。

## 7. 外部统计数据

- 本仓库已提供官方来源数据 `data/external/provincial_stats_2015_2025.csv`（31 个省级单位 × 2015—2025 年，共 341 行，无缺失）：`gdp_per_capita`（万元/人）、`rd_intensity`（%）、`fiscal_per_capita`（万元/人），并保留原始分量与来源说明，详见 `data/external/数据来源与口径说明.md`。
- 数据来源：国家统计局国家数据平台“分省年度数据”（人均地区生产总值、年末常住人口、地方一般公共预算收入）与各年《全国科技经费投入统计公报》（R&D 经费投入强度）；抓取/整理日期 2026-12-15，未插值、未填 0、未缩尾。
- 将包含 `province`、`year` 两列的 `.csv`/`.xlsx` 放入 `data/external/`（见该目录 README）即可替换或补充。
- 自动进行：省份/年份标准化、主键重复检查、变量类型与缺失率概况、匹配报告、未匹配清单。
- 输出 `data/processed/analysis_ready_panel.csv`（仅在提供外部数据时生成）。
- 默认不插值、不填 0、不自动缩尾、不自动删除异常年份。
- 未提供外部数据时：文本生产、描述统计、证据回溯、导出正常运行；融合与模型步骤显示“等待数据”。

## 8. 描述统计与预设面板模型

- 描述统计：`outputs/descriptive_by_year.csv`、`descriptive_by_province.csv`、`outputs/figures/fig1_trend.png`、`fig2_ranking_<年份>.png`、`fig3_heatmap.png`、`outputs/descriptive_report.md`。
- 描述报告采用中性措辞，只报告样本均值/中位数/极值/零命中数，不自动写“持续上升”“差异显著”“驱动”等结论；解释留给研究者。
- 预设模型配置：`configs/preregistered_models_v1.yaml`。模型公式、变量、固定效应、聚类方式预先登记；不允许根据显著性自动增删变量/模型。
- 基线模型形式：

```
attention_per_10k = βX + 省份固定效应 + 年份固定效应 + 误差项
```

- 采用 `statsmodels` OLS，按省份聚类标准误；输出系数、标准误、95% CI、p 值、样本量、省份数、年份数。
- 当前变量单位：`gdp_per_capita`、`fiscal_per_capita` 为万元/人，`rd_intensity` 为百分比点；因变量 `attention_per_10k` 为每万字有效正文的 AI 关键词命中数。
- 外部变量缺失时模型步骤返回 `waiting_data`，不报错、不崩溃。

## 9. 研究工作流编排器

`workflows/agent.py` 中的 `ResearchWorkflowAgent` 是**确定性工作流编排器**（不是 LLM Agent），按固定协议依次调用：

1. `ingest_and_validate_corpus`
2. `build_attention_dataset`
3. `merge_external_panel`
4. `run_descriptive_analysis`
5. `run_preregistered_models`
6. `export_research_package`

每一步返回结构化状态（`status / inputs / outputs / warnings / errors / can_continue`），并写入 `outputs/run_log.json`（含运行时间戳；时间戳不进入核心 CSV，便于稳定复算）。

## 10. 可复现研究包

`outputs/research_package/` 与 `outputs/research_package.zip`（固定 ZIP 时间戳）包含：

- `configs/`：研究协议、预设模型配置
- `data/processed/`：语料清单、省份—年份注意力数据、国务院文本、关键词证据、融合面板（如有）
- `data/external/`：外部统计数据文件与来源口径说明（如有）
- `outputs/`：描述统计表、图、模型结果、质量报告、融合报告、运行日志
- `README_research_package.md`：数据与方法说明
- `研究总结模板.md`：解释性内容保留“待研究者解释”，不编造结论

## 11. 目录结构

```
政策注意力工具/
├── app.py                      # Streamlit 界面
├── main.py                     # 命令行入口
├── launch_ui.py                # 端口选择 + 启动 Streamlit
├── workflows/
│   ├── cleaning.py             # 清洗、有效字数、关键词匹配、句子切分
│   ├── ingest.py               # 面板模式语料接入与质量检查
│   ├── attention.py            # 面板模式注意力与证据
│   ├── external.py             # 外部数据融合
│   ├── analysis.py             # 描述统计与预设面板模型
│   ├── generic.py              # 通用模式：文档级测量、外部融合、描述对比、差异分析
│   ├── reporting.py            # 报告数据准备：区域板块、年度/省份/两省对比汇总
│   ├── protocols.py            # 研究项目协议列表、激活、创建与编辑
│   ├── resources.py            # 常用资料库（政府工作报告、省域统计、参考词表）
│   ├── llm.py                  # 可选 DeepSeek 智能层（议题建议、解读草稿）
│   ├── state.py                # 运行状态记录与过期（stale）判定
│   ├── export.py               # 研究包导出
│   └── agent.py                # ResearchWorkflowAgent 编排器（面板/通用分流）
├── configs/
│   ├── research_protocol_v1.yaml   # 清洗/匹配规则底稿（不再作为固定项目出现）
│   ├── preregistered_models_v1.yaml
│   └── topics/                 # 用户现场创建的研究项目协议（运行时生成）
├── projects/                   # 研究项目的语料与输出（运行时生成）
├── resources/                  # 常用资料库：政府工作报告、省域宏观统计、参考词表
├── data/
│   ├── processed/              # 历史示例输出（不参与默认外壳展示）
│   └── external/               # 历史外部数据副本
├── outputs/                    # 历史示例输出（不参与默认外壳展示）
├── tests/                      # pytest 测试与微型测试语料
├── legacy/                     # 旧版测量审计项目（保留不参与运行）
├── requirements.txt
├── MIGRATION_PLAN.md
├── 启动研究Agent.bat
├── 运行研究流水线.bat
└── 运行测试.bat
```

## 12. 测试

```bash
python -m pytest -q
```

测试覆盖：文本清洗与有效字数、关键词大小写/全半角/重叠匹配、零命中与缺失区别、注意力密度人工核算、省份标准化、重复/异常检查、外部面板合并与未匹配、国务院不进入省级面板、同输入复算、新增报告无需改代码、通用议题端到端流水线、协议切换与关键词解析、大模型建议 JSON 解析、协议修订/指纹与历史快照、步骤过期判定与 run_log 合并、导出仅含本项目协议与过期警告、外部主键冲突阻断与 _dup 列排除、通用地区兜底、证据句最长匹配口径与截断标记、DeepSeek 配置解析、稳健性检查（含替代词典/留一关键词）、人工验证抽样与 Kappa/F1、预注册假设导出。

## 12.1 演示数据包验证结果（AI 政策注意力，现场导入用）

Agent 默认是空外壳，不预置 AI 政策注意力项目；以下数字来自对 `AI政策注意力案例演示数据/` 的端到端验证，可用于现场演示后核对：

- 语料：352 份 `.md` 报告（31 省 + 国务院，2015—2025）；语料检查扫描 352，纳入 352（地区面板 341 + 中央单列 11），人工处理 0。
- 研究数据生产：文档级测量 352 行，地区—年份汇总 341 行，关键词证据 425 行。
- 描述统计（地区文档，仅事实）：2015 年均值 0.1899 → 2024 年 2.9854 → 2025 年 4.2641（每万字）；具体解释留研究者。
- 外部统计：内置省域宏观统计 341 行，与地区—年份面板匹配 341/341，无缺失。
- 关联因素分析（选 `gdp_per_capita`、`rd_intensity`、`fiscal_per_capita`，双向固定效应 + 按地区聚类）：N=341，R²≈0.607；系数约 0.079（p≈0.59）、0.556（p≈0.45）、-0.258（p≈0.70）；均不显著，只作探索性关联解释，不代表因果。
- 测试：`21 passed`。

详细演示步骤与预期结果见 `AI政策注意力案例演示数据/演示步骤与预期结果.md`。

## 13. 已知限制

- 关键词规则基线未做人工金标准验证（效度/信度待补）；隐式表达可能漏检，负面语境可能误收。
- “有效正文字数”剔除标点与空白，但仍未剔除目录/附件等非正文结构。
- 通用模式的外部融合依赖文件名或 CSV 列中的地区/年份标签；未带标签的文档保留在文档级分析中，不猜测、不填 0。
- 外部数据为省级年度宏观统计，31 个聚类单元、11 年，聚类标准误在聚类数有限时需谨慎解读；具体口径见 `resources/省域宏观统计/数据来源与口径说明.md`。
- 关联因素分析为探索性统计关联（相关 + 固定效应回归），不自动做因果识别，也不使用 DID/空间计量；不能自动把结果写成“原因”。
- 旧版多口径审计、DID、任务化等已停用并移入 `legacy/`，仅保留历史参考。
- 项目在 Python 3.14.6 下实测；若使用 Python 3.11，请按 `requirements.txt` 安装兼容版本依赖。
