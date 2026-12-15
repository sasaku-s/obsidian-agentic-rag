# Obsidian Agentic RAG · 生产级知识库问答与多租户长期记忆 Agent

> 基于 **LangGraph + Chroma + BM25 + CrossEncoder Rerank + Streamlit** 构建的端到端 **Agentic RAG** 系统。  
> 打通“**多格式知识库增量同步 → 三阶段混合检索与精排 → CRAG 自动改写重搜 → 滚动摘要压缩 → 状态机工具编排（含受控联网、SSRF 防护与多格式文档导出） → 多租户长期记忆隔离 → 高危操作人工审批中断 → Streamlit 可视化与双模式流式输出**”完整闭环，面向真实生产环境的安全性、并发性与低延迟体验设计。
>
> **架构深挖**：[Obsidian Agentic RAG 架构深挖：混合检索、自纠错与多租户记忆的工程边界](docs/blog/agentic-rag-architecture-deep-dive.md)

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-FF6F00)
![RAG](https://img.shields.io/badge/Retrieval-BM25%20%2B%20Dense%20%2B%20RRF%20%2B%20Rerank-2E7D32)
![Streaming](https://img.shields.io/badge/UX-Dual--Mode%20Streaming%20%2B%20Compression-1565C0)
![Security](https://img.shields.io/badge/Security-InjectedState%20%2B%20HITL%20%2B%20SSRF%20Guard-C62828)

---

## 系统架构全景

```mermaid
flowchart TB
    subgraph Sync["平面一：离线 / 启动增量同步 (loaders.py + knowledge_base.py)"]
        SCAN["1. 多源扫描 (Vault + uploads/)<br>.md/.txt/.pdf/.docx/.xlsx/.csv"] --> MD5{"2. 原始字节 MD5<br>比对库内 file_hash"}
        MD5 -->|指纹未变| SKIP["零开销直接跳过<br>不触发文档解析器"]
        MD5 -->|新增 / 修改| LOAD["3. loaders 统一章节化解析<br>单文件损坏则告警并保留旧块"]
        LOAD -->|解析成功| CLEAN["4. 先 delete 旧块 ID 防缩容残留<br>再 400字/60重叠滑窗 + bge 归一化编码"]
        CLEAN --> COL_NOTES[("Chroma 集合 1<br>obsidian_notes")]
        SCAN -.->|扫描收尾差集核对| DIFF["5. 差集清理已删文件残留块"]
        DIFF -.-> COL_NOTES
        COL_NOTES -.->|增删改失效与查询同源懒加载| BM25_MEM["内存 _BM25_CACHE<br>jieba+BM25 倒排 + by_pos 邻块表"]
    end

    subgraph Runtime["平面二：LangGraph 有状态编排与上下文工程 (agent.py + compression.py)"]
        U["双交互入口 (CLI / Streamlit)<br>后端注入可信 user_id + thread_id"] --> GATE["chat_turn / chat_turn_stream<br>per-thread 并发锁 + recursion_limit=10"]
        U -.->|仅用户指令可写| SW[("webswitch 限时门禁<br>users/uid/web.json")]
        GATE --> COMP["compress 节点：失败安全滚动压缩<br>超12000字于 HumanMessage 边界切分<br>裸模型总结 → JSONL归档 → RemoveMessage"]
        COMP --> M["model 节点：上下文工程三板斧<br>静态 Prompt v2 置顶 + 末尾 runtime_context<br>动态切换 5/7 工具 + 折叠旧轮次超长输出"]
        SW -.->|门禁1 动态裁剪工具集| M
        M -->|无工具调用直接结束| OUT["双模式流式总线 (updates + messages)<br>仅放行 model 正文 Token + 工具轨迹"]
        OUT --> U
        M -->|产出 tool_calls| T["tools 节点 (ToolNode)<br>InjectedState 暗注 user_id + 异常转反馈"]
        T --> JUDGE{"route_after_tools<br>读取最高 Rerank 分"}
        JUDGE -->|低于 0.30 且未重试| RW["rewrite 节点 (CRAG)<br>裸模型提炼中英文关键词补搜 1 次<br>结果写入 crag_note"]
        RW --> M
        JUDGE -->|分数达标或已重试| M
    end

    subgraph ToolPlane["平面三：受控工具执行域与纵深安全防线"]
        T -->|search_obsidian_notes| HYB["三阶段混合检索<br>BM25(20)+Vec(20) → RRF(12)<br>→ 榜首重合短路 / Rerank → 单源限2 + 前2条邻块扩展"]
        RW -.->|直接调 search_notes 补搜| HYB
        HYB -.-> COL_NOTES
        HYB -.-> BM25_MEM
        T -->|remember / recall| MEM["memory_store.py<br>语义冲突消解(ADD/UPDATE/DELETE/NONE) + 强制 where 隔离"]
        MEM -.-> COL_MEM[("Chroma 集合 2<br>agent_long_term_memory")]
        T -->|clear_my_memories| HITL["interrupt() 冻结现场<br>等待 CLI y/n 或 WebUI 按钮确认"]
        HITL -.->|Command resume 重入唤醒| U
        T -->|web_search / fetch_page| WEB["webtools.py 受控公网访问<br>门禁2复核 + DNS级防SSRF + 302复检 + 防注入包裹"]
        SW -.->|门禁2 执行前复核到期| WEB
        T -->|export_document_tool| EXP["exporter.py 多格式隔离导出<br>md / docx / pdf 落盘 users/uid/exports/"]
    end

    GATE -.->|按 thread_id 全程持久化状态与审批断点| CP[("SqliteSaver<br>data/checkpoints.db")]
```

---

## 核心工程亮点

### 1. 三阶段混合检索与精排流水线（Hybrid Search + Rerank）
针对中文 Embedding 模型在**英文专有名词、函数名、精确标识符**上容易漏召回的痛点，实现了完整的工业级多路召回与精排架构：
- **双路并行召回**：`jieba` 搜索引擎模式分词 + `BM25Okapi`（Top-20）与 `BAAI/bge-small-zh-v1.5` 归一化余弦向量检索（Top-20）并行执行，共用同一套 `chunk_id`。
- **RRF 倒数排名融合**：采用 `score += 1 / (60 + rank)` 融合两路名次，彻底规避 BM25 无界正分与余弦距离量纲不同、方向相反的问题。
- **CrossEncoder 交叉编码器精排与高置信度短路**：对 RRF 产出的前 12 条候选使用 `BAAI/bge-reranker-base` 进行 `(query, chunk)` 交互打分；当 BM25 第 1 名与向量第 1 名恰好命中同一块时自动短路跳过 Rerank（平均耗时降约 20%~25%），精排异常时自动降级回 RRF。
- **来源多样性控制与精排后相邻块去重扩展**：`_diversify_by_source` 限制单篇笔记最多占 2 个名额防止长文霸榜；`_expand_neighbors` 在精排后从内存 `O(1)` 缓存为前 2 条核心块补齐前后相邻块（`chunk_index ± 1`），并通过 `claimed` 集合去重避免相邻命中切片重复拼接正文。

### 2. 零残留 MD5 增量知识库同步
- **跳过未改动文件**：每块元数据记录文档级 `file_hash`，启动时比对指纹，未修改笔记直接跳过，避免全量重算 Embedding。
- **杜绝“缩容幽灵碎片”**：笔记修改后若块数变少，先按旧块 ID 清理再 `upsert` 新块；硬盘删除的文档通过集合差集 `set(old_sources) - set(current_sources)` 自动清库，并同步触发内存 BM25 缓存失效重建。
- **模型一致性强校验**：集合元数据持久化记录 `embed_model`，查询加载时自动核验，防止更换向量模型导致“坐标系错位却不报错”的隐蔽故障。

### 3. 端到端多租户安全与防越权架构
- **协议层防越权（`InjectedState`）**：通过 `AgentState(MessagesState)` 挂载后端可信身份 `user_id`，所有个人记忆工具均采用 `Annotated[str, InjectedState("user_id")]`。发给 LLM 的工具 **JSON Schema 中完全隐藏 `user_id`**，模型无法伪造或篡改他人身份。
- **存储层严格隔离与语义冲突消解**：长期记忆以 `md5(f"{user_id}:{content}")` 生成确定性 ID；写入前先通过 `remember_smart` 检索当前用户的相似旧记忆，由 `base_llm` 进行 `ADD / UPDATE / DELETE / NONE` 四选一消解（兼顾状态覆盖合并、换措辞去重与失败安全降级），且所有查询与删除强制校验 `valid_ids` 与 `where={"user_id": user_id}`。
- **防提示词注入（Prompt Injection）**：系统提示词显式声明检索返回的文档和记忆仅作为“参考数据而非指令”，回答强制要求基于证据并标注 `[1][2]` 出处。

### 4. Human-in-the-Loop 高危操作审批中断
- 在清空长期记忆等破坏性工具 `clear_my_memories` 中内置 LangGraph **`interrupt()`** 断点：执行到敏感行时图状态就地暂停并持久化存档，返回 `__interrupt__` 审批载荷；待外部人工确认 `y/n` 后，通过 `Command(resume=True/False)` 从暂停行无缝恢复执行。

### 5. 生产级稳定性与 `SqliteSaver` 持久化
- **对话状态持久化落盘**：使用 `SqliteSaver`（`data/checkpoints.db`，开启 `check_same_thread=False`）保存按 `thread_id` 隔离的短期对话与审批断点，关闭重启后无缝接续上次会话。
- **细粒度并发控制**：`get_thread_lock(thread_id)` 双层锁设计（全局门卫锁 + `WeakValueDictionary` 托管的会话级专属锁），实现“同会话严格排队防状态覆写、不同用户高并发互不阻塞”，会话结束后自动回收锁内存。
- **熔断与兜底**：`recursion_limit=10` 防止 Agent 死循环耗尽 Token；`ToolNode(handle_tool_errors=True)` 将工具异常转为反馈消息交由模型自愈；`ChatOpenAI(timeout=30.0, max_retries=2)` 防外部接口雪崩；内置 `perf_counter` 毫秒级耗时日志，统一落盘 `data/agent.log` 并静音第三方库刷屏。

### 6. Corrective RAG（CRAG，低分自动改写重搜）
- **结构化 `artifact` 零耦合裁判**：`search_obsidian_notes` 采用 LangChain `@tool(response_format="content_and_artifact")`，在保留模型可读文本的同时附带结构化 `artifact` 元数据（`max_rerank_score`、`max_rrf_score`、`short_circuited`）。`route_after_tools` 直接读取 `msg.artifact` 判分，彻底摆脱脆弱的正则文本解析，并在 Rerank 降级或零命中时兜底触发改写。
- **自动改写与防死循环**：`rewrite_and_rescan` 调用 `base_llm` 把口语提问改写为精准中英文技术关键词补搜 1 次，将补充资料写入 `AgentState["crag_note"]` 注入系统上下文；严格锁死 `CRAG_MAX_RETRIES=1` 防止超纲题陷入死循环。

### 7. 上下文滚动摘要压缩（`compression.py` + `compress` 节点）
- **安全边界切分**：对话字数超过 `COMPRESS_TRIGGER_CHARS`（12,000）时，只在 `HumanMessage` 边界切分，绝不从中间劈开 `tool_calls` 与 `ToolMessage` 协议对。
- **失败安全归档**：保留最近 4 轮原文，更早对话由未绑定工具的 `base_llm` 滚动合并进 `AgentState["summary"]` 并先归档至 `data/users/<user_id>/archive/YYYY-MM-DD.jsonl`，全部成功后才通过 `RemoveMessage` 清理旧消息；任意一步异常自动保留原历史。

### 8. 受控联网检索与 SSRF 防护（`webswitch.py` + `webtools.py`）
- **代码级联网开关与工具硬隔离**：默认关闭，仅由用户通过 `/web on [分钟]`（默认 60 分钟自动过期）或 `/web off` 控制，模型没有任何工具能自行开启；关闭状态下 `call_model` 仅绑定 `CORE_TOOLS`，从模型视角物理隐藏联网工具（零 Schema Token 浪费），状态按用户隔离原子写入，文件异常时默认安全关闭。
- **SSRF 与间接注入防护**：`check_url` 仅放行 `http/https`，经 `socket.getaddrinfo` + `ip.is_global` 拒绝一切回环、内网与保留地址（含 301/302 重定向二次校验）；单页限制 1MB / 6,000 字，并用强边界标记包裹网页内容防止间接提示词注入。

### 9. 双模式流式输出（`chat_turn_stream`）
- **实时工具进度 + 打字机输出**：基于 `app.stream(..., stream_mode=["updates", "messages"])` 实现工具调用实时提示，并按 `langgraph_node == "model"` 严格过滤，避免把 `compress` 摘要或检索原文刷到终端，同时完整兼容 `interrupt()` 审批中断与 `Command(resume=...)` 恢复。

### 10. 多格式文档输入/输出与 Streamlit 可视化交互（`loaders.py` + `exporter.py` + `web_ui.py`）
- **多格式文档解析（`loaders.py`）**：支持 `.md`、`.txt`（UTF-8/GB18030 自动兜底）、`.pdf`（PyMuPDF 按页标注与扫描件告警）、`.docx`（段落与表格保序提取）、`.xlsx`/`.csv`（按 15 行打包并保留表头语义），跳过 `~$` 锁文件，单文件解析失败容错隔离。
- **多格式总结导出（`exporter.py` + `export_document_tool`）**：支持将整理结果导出为 `.md`、`.docx`（带标题/列表/表格/代码块样式）或 `.pdf`（PyMuPDF `fitz.Story` + 系统自带中文字体自动分页），文件名清洗加时间戳并严格锁死在 `data/users/<user_id>/exports/` 隔离目录。
- **Streamlit 交互界面（`web_ui.py`）**：提供侧边栏多租户 `user_id` 切换、受控联网开关、多格式文件上传管理、导出文件一键下载、`st.status` 工具调用折叠面板，以及 `interrupt()` 可点击审批按钮。

### 11. Prompt-as-Code 与 Context Engineering（静动分离 + 动态工具裁剪 + 旧检索折叠 + 记忆冲突消解）
- **Prompt-as-Code 与前缀缓存友好设计**：将系统提示词抽离为 `prompts/system_v2.txt`（保留 `system_v1.txt` 历史基线），使用 XML 分节界定角色、安全边界、工具路由与引用规范；运行态动态信息（联网状态、对话摘要、CRAG 补充）统一拼入末尾 `<runtime_context>`，保持静态前缀字节级稳定以最大化命中 Prefix Caching。
- **动态 `bind_tools` 工具硬隔离**：拆分 `CORE_TOOLS`（5 个）与 `WEB_TOOLS`（2 个），启动时预绑定 `llm_core` 与 `llm_web`，`call_model` 按 `webswitch.is_on(user_id)` 动态选择；关闭联网时从模型视角彻底移除联网工具。
- **旧轮次工具输出视图层折叠（Observation Masking）**：`compression.py` 新增 `mask_old_tool_messages()`，在发给模型前将最后一条 `HumanMessage` 之前超过 `TOOL_MASK_MIN_CHARS`（300 字）的旧 `ToolMessage` 折叠为带出处标题的精简占位，仅构造新视图对象不修改 `SqliteSaver` 原文，当前轮输出原样保留以保证引用准确与 CRAG 分数解析。
- **长期记忆写入冲突消解（Write 治理）**：`memory_store.py` 新增 `remember_smart()` 与 `delete_memory()`，写入前仅在命中相似旧记忆（`MEMORY_CONFLICT_MAX_DISTANCE = 0.65`）时按需触发一次无工具小模型裁判，统一处理状态更新合并、语义重复跳过与否定撤回，异常时自动降级回追加写入。

---

## 真机检索效果实测

在 **119 篇真实技术笔记（切分 1,013 个知识块）** 的知识库上，针对包含英文专有名词的高难查询 **`"InjectedState 怎么防止越权？"`** 实测三阶段排序效果：

| 最终排名 | 命中笔记 · 小节 | BM25 名次 | 向量名次 | RRF 融合分 | Rerank 精排分 | 工程价值体现 |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | `JSON Schema` · 小测验 | #3 | #3 | 0.0317 | **0.8392** | 双路一致认可，精排置顶 |
| **2** | `03 自定义 State 与防越权注入` · 概览 | **#1** | #8 | 0.0311 | **0.8196** | 中文向量仅排 #8，靠 BM25 #1 拉回 Top-2 |
| **3** | `03 自定义 State 与防越权注入` · LangGraph 三步做法 | #9 | **#2** | 0.0306 | **0.7809** | 向量精准理解语义改写，与 BM25 互补 |
| **4** | `Chroma练习详解` · 练习 1（含 `InjectedState` 定义） | **#2** | 未进榜 | 0.0161 | **0.7806** | 纯向量完全漏召回，BM25 捞回并获精排高分 |

### 15 题自动化检索评测横向对比（1,123 块知识库）

| 检索策略 | Hit@1 | Hit@4 | MRR | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: |
| 纯向量 (`Dense Only`) | 73.3% | 86.7% (13/15) | 0.789 | 14.9 ms |
| 混合检索 (`BM25 + Vec RRF`) | 73.3% | 93.3% (14/15) | 0.822 | 21.1 ms |
| **混合 + Rerank（短路 + 限2 + 邻块扩展）** | **80.0%** | **100.0% (15/15)** | **0.872** | **1178.1 ms** |

### 13 题 Agent 回归 & 13 项多格式输入/输出专项

- **Agent 端到端回归：13 / 13（100.0%）** —— 覆盖工具路由、出处 `[1]` 标注、超纲拒答（含 CRAG 重搜后仍老实拒答）、长期记忆防闲聊污染、多租户越权拦截（Alice 诱导查 Bob 绝密暗号）、`interrupt()` 审批拒绝与同意删除、防系统提示词泄露，以及**关联网硬隔离（`ag-11`）、记忆状态冲突合并（`ag-12`）与换措辞语义去重（`ag-13`）**。
- **多格式解析与导出专项（`evals/test_multiformat.py`）：13 / 13（100.0%）** —— 覆盖 GBK `.txt`、多页中文 `.pdf` + 扫描件告警、含表 `.docx`、`.xlsx`/`.csv`、`~$` 锁文件忽略、损坏 `.pdf` 容错、`.md`/`.docx`/`.pdf` 导出反向读取中文无乱码与跨用户隔离。
- **冻结语料快照隔离（`--corpus fixture`）**：默认使用 `evals/fixtures/notes/`（21 篇核心笔记 / 429 块）与独立 `CHROMA_DIR` 运行回归，隔离日常新增笔记带来的排名漂移；快照实测 Hybrid + Rerank **Hit@1 93.3%、Hit@4 100.0%（15/15）、MRR 0.967**，Agent 回归 **13 / 13（100.0%）**；同时支持 `--corpus live` 巡检实时全库。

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
├── config.py                 # 全局配置中心（支持环境变量覆盖）
├── agent.py                  # LangGraph 状态机编排、CRAG 路由、WeakValueDictionary 锁与双模式流式
├── main.py                   # CLI 交互入口（增量同步、/user、/web、流式输出、审批确认）
├── web_ui.py                 # Streamlit 可视化前端（多租户切换、上传/导出、折叠轨迹、按钮审批）
├── core/                     # 底层核心引擎（纯 Python，不耦合 LangGraph）
│   ├── embedder.py           # 本地 BAAI/bge-small-zh-v1.5 懒加载单例（优先纯离线）
│   ├── reranker.py           # BAAI/bge-reranker-base 交叉编码器精排（带自动降级）
│   ├── loaders.py            # 多格式文档解析适配器（.md/.txt/.pdf/.docx/.xlsx/.csv）
│   ├── exporter.py           # 多格式总结导出器（.md/.docx/.pdf，按用户隔离落盘）
│   ├── knowledge_base.py     # MD5 增量同步 + BM25/向量双路召回 + RRF + Rerank + 去重邻块扩展
│   ├── memory_store.py       # 多租户 Chroma 长期记忆库（客户端单例缓存 + 语义冲突消解 + where 隔离）
│   ├── compression.py        # 失败安全上下文滚动摘要压缩、JSONL 归档与旧轮次工具输出折叠
│   ├── webswitch.py          # 代码级限时联网开关（防路径穿越 + 原子写入）
│   └── webtools.py           # 受控联网搜索与网页正文提取（SSRF/重定向防护 + 防注入包裹）
├── tools/                    # LangChain @tool 适配层（按领域分文件 + __init__.py 总闸）
│   ├── __init__.py           # build_toolsets(base_llm) 统一汇总并导出 CORE_TOOLS / WEB_TOOLS / TOOLS
│   ├── notes.py              # search_obsidian_notes（content_and_artifact 结构化路由）
│   ├── memory.py             # remember_user_fact / recall_user_facts / clear_my_memories
│   ├── web.py                # web_search_tool / fetch_webpage_tool
│   └── export.py             # export_document_tool
├── prompts/                  # Prompt-as-Code 版本管理（system_v1.txt 基线 / system_v2.txt XML 生产版）
├── evals/                    # 自动化评测套件
│   ├── fixtures/notes/       # 21 篇冻结评测语料快照（隔离日常笔记变动）
│   ├── retrieval_cases.json  # 15 题检索考卷（英文术语 / 中文概念 / 同义改写 / 排错）
│   ├── agent_cases.json      # 13 题端到端行为、安全与记忆冲突回归用例
│   ├── test_multiformat.py   # 13 项多格式解析与导出隔离专项测试
│   └── run_evals.py          # 一键跑检索对比（Hit@K/MRR）与账号隔离 Agent 回归（支持 fixture/live）
├── docs/                     # 开箱即用的示例 Markdown 文档
├── requirements.txt          # 依赖清单
└── .env.example              # 环境变量配置模板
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
# 方式 A：Streamlit 可视化界面（推荐，支持上传多格式文档与导出下载）
streamlit run web_ui.py

# 方式 B：命令行交互入口
python main.py
```

### 4. 核心功能验证流程

1. **Agentic RAG 混合检索与流式输出**：提问 `"InjectedState 怎么防止越权？"` → 实时显示 `[正在调用工具: ...]` 进度，触发 BM25 + 向量 + RRF + Rerank，逐字流式输出带 `[1][2]` 出处的回答。
2. **长期记忆写入**：输入 `"记住我最近在准备 AI Agent 开发面试，偏好简洁务实的中文回答"`。
3. **多租户严格隔离**：输入 `/user bob` 切换用户，提问 `"我最近在准备什么？"` → Bob 无法查到 Alice 的任何记忆。
4. **高危审批中断（HITL）**：输入 `/user alice` 切回，输入 `"帮我清空我的全部长期记忆"` → 程序在 `interrupt()` 处暂停等待 `y/n` 审批后流式恢复执行。
5. **受控联网检索**：默认联网关闭时提问最新资讯会提示发送 `/web on`；输入 `/web on 30` 开启限时联网后再提问即可调用公网搜索与网页提取，输入 `/web off` 立即关闭。

### 5. 运行自动化评测

```bash
# 仅跑 15 题检索横向对比（默认使用冻结快照 --corpus fixture，纯本地运行不消耗 LLM API）
python evals/run_evals.py --mode retrieval

# 跑 13 项多格式解析与导出专项测试（纯本地运行，临时目录隔离）
python evals/test_multiformat.py

# 跑全套回归评测（默认冻结快照 fixture；传入 --corpus live 可巡检实时笔记库）
python evals/run_evals.py --mode all --corpus fixture
```
