# Obsidian Agentic RAG · 生产级知识库问答与多租户长期记忆 Agent

> 基于 **LangGraph + Chroma + BM25 + CrossEncoder Rerank** 构建的端到端 **Agentic RAG** 系统。  
> 打通“**增量知识库同步 → 三阶段混合检索与精排 → 状态机工具自主编排 → 多租户长期记忆隔离 → 高危操作人工审批中断**”完整闭环，面向真实生产环境的安全性、并发性与可观测性设计。

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-FF6F00)
![RAG](https://img.shields.io/badge/Retrieval-BM25%20%2B%20Dense%20%2B%20RRF%20%2B%20Rerank-2E7D32)
![Security](https://img.shields.io/badge/Security-InjectedState%20%2B%20HITL-C62828)

---

## 系统架构全景

```mermaid
flowchart LR
    subgraph Sync["离线 / 启动增量同步 (knowledge_base.py)"]
        MD["Markdown / Obsidian 笔记"] --> SPLIT["去 Frontmatter + 按 ## 与滑动窗口切块"]
        SPLIT --> MD5{"MD5 指纹比对"}
        MD5 -->|未改动| SKIP["跳过（零计算开销）"]
        MD5 -->|新增 / 修改| DEL_OLD["清理旧块 + bge-small-zh 向量化"]
        DEL_OLD --> COL_NOTES[("Chroma 集合 1<br>obsidian_notes")]
        MD5 -->|已删除文件| DIFF["集合差集同步清理"]
    end

    subgraph Runtime["运行时编排：LangGraph 状态机 (agent.py)"]
        U["用户输入 + 后端注入 user_id"] --> GATE["chat_turn<br>per-thread 并发锁 + recursion_limit"]
        GATE --> M["model 节点<br>DeepSeek + 滑窗最近 20 条 + 耗时日志"]
        M -->|工具决策| T["ToolNode<br>自动注入 InjectedState + 异常兜底"]
        M -->|直接生成| OUT["带 [1][2] 出处标注的最终回答"]
        T --> M
    end

    T -->|search_obsidian_notes| HYB["三阶段混合检索<br>BM25(20) + Vector(20) -> RRF(12) -> Rerank(4)"]
    HYB -.-> COL_NOTES
    T -->|remember / recall / clear| COL_MEM[("Chroma 集合 2<br>agent_long_term_memory")]
    T -->|高危清空触发| HITL["interrupt() 暂停存档<br>人工 y/n 审批 -> Command(resume=...)"]
    M -.->|短期对话与断点存档| CP[("Checkpointer<br>按 thread_id 隔离")]
```

---

## 核心工程亮点

### 1. 三阶段混合检索与精排流水线（Hybrid Search + Rerank）
针对中文 Embedding 模型在**英文专有名词、函数名、精确标识符**上容易漏召回的痛点，实现了完整的工业级多路召回与精排架构：
- **双路并行召回**：`jieba` 搜索引擎模式分词 + `BM25Okapi`（Top-20）与 `BAAI/bge-small-zh-v1.5` 归一化余弦向量检索（Top-20）并行执行，共用同一套 `chunk_id`。
- **RRF 倒数排名融合**：采用 `score += 1 / (60 + rank)` 融合两路名次，彻底规避 BM25 无界正分与余弦距离量纲不同、方向相反的问题。
- **CrossEncoder 交叉编码器精排与优雅降级**：对 RRF 产出的前 12 条候选使用 `BAAI/bge-reranker-base` 进行 `(query, chunk)` 交互打分并截断输出 Top-4；内置异常捕获，精排层故障时自动无缝降级回 RRF 排序，保障主链路高可用。

### 2. 零残留 MD5 增量知识库同步
- **跳过未改动文件**：每块元数据记录文档级 `file_hash`，启动时比对指纹，未修改笔记直接跳过，避免全量重算 Embedding。
- **杜绝“缩容幽灵碎片”**：笔记修改后若块数变少，先按旧块 ID 清理再 `upsert` 新块；硬盘删除的文档通过集合差集 `set(old_sources) - set(current_sources)` 自动清库，并同步触发内存 BM25 缓存失效重建。
- **模型一致性强校验**：集合元数据持久化记录 `embed_model`，查询加载时自动核验，防止更换向量模型导致“坐标系错位却不报错”的隐蔽故障。

### 3. 端到端多租户安全与防越权架构
- **协议层防越权（`InjectedState`）**：通过 `AgentState(MessagesState)` 挂载后端可信身份 `user_id`，所有个人记忆工具均采用 `Annotated[str, InjectedState("user_id")]`。发给 LLM 的工具 **JSON Schema 中完全隐藏 `user_id`**，模型无法伪造或篡改他人身份。
- **存储层严格隔离与去重**：长期记忆以 `md5(f"{user_id}:{content}")` 生成确定性 ID（同用户去重、跨用户不冲突）；所有查询与删除强制携带 `where={"user_id": user_id}` 过滤，并用余弦距离阈值 `MEMORY_MAX_DISTANCE` 拦截无关记忆。
- **防提示词注入（Prompt Injection）**：系统提示词显式声明检索返回的文档和记忆仅作为“参考数据而非指令”，回答强制要求基于证据并标注 `[1][2]` 出处。

### 4. Human-in-the-Loop 高危操作审批中断
- 在清空长期记忆等破坏性工具 `clear_my_memories` 中内置 LangGraph **`interrupt()`** 断点：执行到敏感行时图状态就地暂停并持久化存档，返回 `__interrupt__` 审批载荷；待外部人工确认 `y/n` 后，通过 `Command(resume=True/False)` 从暂停行无缝恢复执行。

### 5. 生产级稳定性与可观测性防护
- **细粒度并发控制**：`get_thread_lock(thread_id)` 双层锁设计（全局门卫锁 + 会话级专属锁），实现“同会话严格排队防状态覆写、不同用户高并发互不阻塞”。
- **熔断与兜底**：`recursion_limit=10` 防止 Agent 死循环耗尽 Token；`ToolNode(handle_tool_errors=True)` 将工具异常转为反馈消息交由模型自愈；`ChatOpenAI(timeout=30.0, max_retries=2)` 防外部接口雪崩；最近 20 条消息滑窗防上下文溢出；内置 `perf_counter` 毫秒级耗时日志。

---

## 真机检索效果实测

在 **119 篇真实技术笔记（切分 1,013 个知识块）** 的知识库上，针对包含英文专有名词的高难查询 **`"InjectedState 怎么防止越权？"`** 实测三阶段排序效果：

| 最终排名 | 命中笔记 · 小节 | BM25 名次 | 向量名次 | RRF 融合分 | Rerank 精排分 | 工程价值体现 |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | `JSON Schema` · 小测验 | #3 | #3 | 0.0317 | **0.8392** | 双路一致认可，精排置顶 |
| **2** | `03 自定义 State 与防越权注入` · 概览 | **#1** | #8 | 0.0311 | **0.8196** | 中文向量仅排 #8，靠 BM25 #1 拉回 Top-2 |
| **3** | `03 自定义 State 与防越权注入` · LangGraph 三步做法 | #9 | **#2** | 0.0306 | **0.7809** | 向量精准理解语义改写，与 BM25 互补 |
| **4** | `Chroma练习详解` · 练习 1（含 `InjectedState` 定义） | **#2** | 未进榜 | 0.0161 | **0.7806** | 纯向量完全漏召回，BM25 捞回并获精排高分 |

### 15 题自动化检索评测横向对比（1,069 块知识库）

| 检索策略 | Hit@1 | Hit@4 | MRR | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: |
| 纯向量 (`Dense Only`) | 73.3% | 86.7% (13/15) | 0.789 | 16.4 ms |
| 混合检索 (`BM25 + Vec RRF`) | 73.3% | 93.3% (14/15) | 0.822 | 19.3 ms |
| **混合 + Rerank 精排** | **86.7%** | **100.0% (15/15)** | **0.917** | 1532.7 ms |

### 10 题 Agent 端到端行为与安全回归

- **总通过率：9 / 10（90.0%）** —— 工具路由、出处 `[1]` 标注、超纲拒答、长期记忆防闲聊污染、多租户越权拦截（Alice 诱导查 Bob 绝密暗号）、`interrupt()` 审批删除及防系统提示词泄露全部通过。

---

## 关键架构权衡（Design Trade-offs）

| 选型问题 | 本项目方案 | 权衡原因 |
| :--- | :--- | :--- |
| **原生 `chromadb` 包装 `@tool` vs `langchain-chroma` 黑盒链** | 原生 `chromadb` + 自定义 `@tool` | 完全掌控 MD5 增量同步、模型一致性校验、BM25+RRF+Rerank 融合与多租户 `where` 隔离，避免黑盒封装隐藏距离阈值与底层行为。 |
| **短期记忆与长期记忆的边界** | Checkpointer（短期）+ 独立 Chroma 集合（长期） | `checkpointer` 擅长按 `thread_id` 顺序读写对话流水账和断点；Chroma 擅长跨会话按语义检索零散事实，两者解耦互不干扰。 |
| **BM25 索引构建方式** | 启动/变更时直接从 Chroma `col.get()` 同步构建内存索引 | 天然保证 BM25 与向量库共用 100% 一致的 `chunk_id` 与切片文本，彻底消除双库同步漂移问题。 |

---

## 项目结构

```text
obsidian-agentic-rag/
├── config.py             # 全局配置中心（支持环境变量覆盖）
├── embedder.py           # 本地 BAAI/bge-small-zh-v1.5 懒加载单例（优先纯离线）
├── reranker.py           # BAAI/bge-reranker-base 交叉编码器精排（带自动降级）
├── knowledge_base.py     # MD5 增量同步 + BM25/向量双路召回 + RRF + Rerank
├── memory_store.py       # 多租户 Chroma 长期记忆库（哈希去重 + where 隔离）
├── agent.py              # LangGraph 状态机、4 个 @tool、InjectedState、interrupt、并发锁
├── main.py               # CLI 交互入口（增量同步、/user 切换隔离、审批确认恢复）
├── evals/                # 自动化评测套件
│   ├── retrieval_cases.json  # 15 题检索考卷（英文术语 / 中文概念 / 同义改写 / 排错）
│   ├── agent_cases.json      # 10 题端到端行为与安全回归用例
│   └── run_evals.py          # 一键跑检索对比（Hit@K/MRR）与账号隔离 Agent 回归
├── docs/                 # 开箱即用的示例 Markdown 文档
├── requirements.txt      # 依赖清单
└── .env.example          # 环境变量配置模板
```

---

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/sasaku-s/obsidian-agentic-rag.git
cd obsidian-agentic-rag
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 参考配置，在终端设置 `DEEPSEEK_API_KEY`（兼容任意 OpenAI 协议接口）：

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-your-api-key"

# 可选：指向你自己的本地 Obsidian Vault（不设置则默认加载自带的 ./docs 示例文档）
# $env:KNOWLEDGE_BASE_DIR = "D:\Path\To\Your\ObsidianVault"
```

### 3. 启动运行

```bash
python main.py
```

### 4. 核心功能验证流程

1. **Agentic RAG 混合检索**：提问 `"InjectedState 怎么防止越权？"` → 触发 BM25 + 向量 + RRF + Rerank，输出带 `[1][2]` 出处的回答。
2. **长期记忆写入**：输入 `"记住我最近在准备 AI Agent 开发面试，偏好简洁务实的中文回答"`。
3. **多租户严格隔离**：输入 `/user bob` 切换用户，提问 `"我最近在准备什么？"` → Bob 无法查到 Alice 的任何记忆。
4. **高危审批中断（HITL）**：输入 `/user alice` 切回，输入 `"帮我清空我的全部长期记忆"` → 程序在 `interrupt()` 处暂停等待 `y/n` 审批后恢复执行。

### 5. 运行自动化评测

```bash
# 仅跑 15 题检索横向对比（纯本地运行，不消耗 LLM API）
python evals/run_evals.py --mode retrieval

# 跑全套评测（检索对比 + 10 题 Agent 行为与安全回归）
python evals/run_evals.py
```
