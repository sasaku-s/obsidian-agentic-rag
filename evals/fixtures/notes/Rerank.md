---
tags:
  - 开发名词
aliases:
  - 重排
  - 重排序
  - Reranker
  - Cross-Encoder
created: 2026-11-14
---

# Rerank

> 一句话：Rerank（重排）是 RAG 检索的第二道筛子：先用快但粗的方法召回几十条候选，再用一个专门的打分模型把"问题和每一条"放在一起细读、重新排序，只留下最相关的几条交给大模型。

## 是什么
- 直觉：招聘时先**筛简历**（关键词、学历，几秒一份，筛出 20 人），再**逐个面试**（慢，但看得准，选出 3 人）。召回是筛简历，重排是面试。
- 准确说法：重排模型通常是**交叉编码器（Cross-Encoder）**，把"问题 + 一个块"拼成一段输入，整段一起读，输出一个相关性分数。它和 [[Embedding]] 的区别：

| | Embedding（双编码器） | Rerank（交叉编码器） |
|---|---|---|
| 怎么算 | 问题和块**各算各的**向量，再比距离 | 问题和块**拼在一起**读，直接打分 |
| 能不能提前算 | 能，块的向量建索引时就存好了 | 不能，每来一个问题都要和每个候选重新算一遍 |
| 速度 | 快，几百万条也能毫秒级 | 慢，只适合几十条 |
| 准确度 | 较粗 | 更准，能看出"问题问的是 A，这块只是顺便提到 A" |

- 不像的地方：面试官会"理解"候选人；重排模型只是比 Embedding 看得更细，它判断的仍然是"相关不相关"，不是"说得对不对"。召回阶段漏掉的块，它也救不回来。

## 用来干什么
1. **RAG 的精排**：[[混合检索]]召回 20–50 条 → 重排 → 取前 3–5 条拼进 [[Prompt]]。这是生产级 RAG 最常见的结构。
2. **省上下文、省钱**：重排后只送最相关的几条给大模型，比一股脑送 20 条更便宜，回答也更聚焦。
3. **过滤不相关的结果**：重排分数太低就整条丢掉，避免把无关资料塞给模型、诱导它乱答；一条都不剩时，可以直接回答"笔记里没有"。
4. **Agent 的工具或记忆筛选**：候选工具描述、历史记忆很多时，先粗召回，再精排挑出最相关的几条。
- 替代方案：
  - **不重排**，直接用混合检索的前 k 条：最简单，数据少、检索已经够准时完全可以。
  - **让大模型来排序**（"下面 20 段，哪几段和问题有关？"）：效果好，但每次都要多调一次大模型，又慢又贵。
  - 专门的重排模型介于两者之间，是最常见的选择。

## 怎么用 / 在代码里长什么样

| 环节 | 代码里的样子 |
|---|---|
| 加载模型 | `CrossEncoder("BAAI/bge-reranker-base")`（本地）；或调用 Cohere、Jina、Voyage 等的 rerank API |
| 打分 | `scores = reranker.predict([(问题, 块1), (问题, 块2), ...])` |
| 一步排好 | `reranker.rank(问题, 块列表, top_k=3)` → `[{"corpus_id": 1, "score": ...}, ...]` |
| 在流水线里的位置 | `召回 N 条 → rerank → 取前 k 条 → 拼 Prompt` |
| 两个数字 | 召回数 N（如 20）要明显大于最终数 k（如 3–5） |

**新手坑：**
- **召回太少，重排白做**：只召回 5 条，再重排取 5 条，只是换了个顺序，送给大模型的内容完全一样。召回数 N 要明显大于最终数 k。
- **重排救不回召回漏掉的块**：正确的块没进前 N，重排根本看不到它。所以召回阶段要"宁多勿漏"。
- **对所有块都重排**：580 块每次都过一遍交叉编码器会非常慢，重排只能用在召回后的少量候选上。
- **分数的含义要先确认**：有的模型、库版本输出的是 0–1 的概率，有的是没有范围的原始分（logits），可能是负数。阈值不能照抄别人的，要先打印分数看看，再用评测集来定。重排分数也不能和 [[BM25]] 分数、余弦距离拿来比较。
- **超长截断**：重排模型也有输入长度上限，"问题 + 块"一起算。块太长时，后半段会被截掉。
- **多一个模型，就多一份延迟**：在 CPU 上给 20 条打分，可能要零点几秒到几秒。要和效果的提升一起权衡。

## 小例子
```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("BAAI/bge-reranker-base", cache_folder="./models")
TOP_N = 2           # 最终留几条
MIN_SCORE = 0.3     # 低于这个分数就丢掉（先打印分数看看，再定这个值）

question = "HNSW 是什么"
candidates = [      # 混合检索召回的候选（真实项目里是 20 条，这里写 4 条示意）
    {"id": "RAG.md#7", "text": "RAG 小例子：先检索资料，再拼进提示词让模型回答"},
    {"id": "向量数据库.md#1", "text": "向量数据库用 ANN 索引（如 HNSW）在百万条里毫秒级返回"},
    {"id": "Chunk.md#9", "text": "谁来切块、切块效果受什么影响"},
    {"id": "向量数据库.md#8", "text": "hnsw:space 指定距离算法，HNSW 是 Chroma 用的索引算法"},
]

pairs = [(question, c["text"]) for c in candidates]   # 问题和每块配成一对
scores = reranker.predict(pairs)                       # 每对一个分数，越大越相关

for c, s in zip(candidates, scores):
    c["rerank_score"] = float(s)

ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
top = [c for c in ranked if c["rerank_score"] >= MIN_SCORE][:TOP_N]

for c in top:
    print(f'{c["rerank_score"]:.3f}  {c["id"]}')
if not top:
    print("没有足够相关的资料，回答：笔记里没有")

# 等价的一步写法：reranker.rank(question, [c["text"] for c in candidates], top_k=TOP_N)
```
**未实际运行**：运行需要下载约 1 GB 的重排模型，笔记库问答项目还没有接入。API 写法已按本机 sentence-transformers 6.3 的函数签名核对。预期结果：两条讲 HNSW 的"向量数据库"块排在前两名。

## 逐行讲解
- **第 1 行** `from sentence_transformers import CrossEncoder` —— 和 Embedding 用的是同一个库，但类不同：`SentenceTransformer` 是"各算各的向量"，`CrossEncoder` 是"一对一起读"。AI 代码里看到 `CrossEncoder`、`rerank`、`reranker`，就是这一步。
- **第 3 行** `CrossEncoder("BAAI/bge-reranker-base", cache_folder="./models")` —— 加载中文效果不错的开源重排模型，和 bge Embedding 是同一家出的。`cache_folder` 和 `embedder.py` 一样，让模型下载到项目文件夹里。它是**另一个模型**，和 Embedding 模型分开下载、分开加载。
- **第 4–5 行** `TOP_N`、`MIN_SCORE` —— 两个要调的数，应该放进 `config.py`。`MIN_SCORE` 的注释很重要：分数的范围取决于模型和库版本，**不能照抄**。
- **第 7–14 行** `candidates` —— 每条候选是一个[[字典 dict]]，带着 `id` 和 `text`。真实项目里，它来自 `hybrid.py` 的召回结果，数量应该是 20 左右，远多于最终要的 2 条。
- **第 16 行** `pairs = [(question, c["text"]) for c in candidates]` —— 用[[列表推导式]]把问题和每块配成一个[[元组 tuple 与集合 set]]。**同一个问题重复出现在每一对里**，这正是交叉编码器的特点：每一对都要单独读一遍，所以候选越多越慢。
- **第 17 行** `scores = reranker.predict(pairs)` —— 一次给所有对打分，返回和 `pairs` 等长的一串数字，顺序一一对应。分数越大越相关，这一点和 Chroma 的距离正好相反。
- **第 19–20 行** `for c, s in zip(...): c["rerank_score"] = float(s)` —— 把分数写回每条候选。`float(s)` 把 numpy 的数字转成普通 Python 数字，方便打印、存成 JSON。原来的 BM25 分数、距离都不用了，**重排后只看这一个分数**。
- **第 22 行** `sorted(..., key=lambda c: c["rerank_score"], reverse=True)` —— 按重排分数从大到小排（见 [[lambda：随手写的小函数]]）。
- **第 23 行** `[c for c in ranked if ... >= MIN_SCORE][:TOP_N]` —— 两道筛：先去掉分数太低的，再用[[切片]]取前 TOP_N 条。顺序不能反：先截断再过滤，可能一条都不剩。
- **第 25–28 行** 打印，以及"一条都没有"的处理 —— `if not top` 时直接说"笔记里没有"，不去调大模型。这是重排带来的额外好处：**有了"够不够相关"的判断依据，就能拒答**，减少模型凭空编造。
- **第 30 行** 注释里的 `reranker.rank(...)` —— 库自带的一步写法，返回 `[{"corpus_id": 下标, "score": 分数}, ...]`。`corpus_id` 是候选在列表里的位置，要拿它回到 `candidates` 里取出原文和 id。

## 小测验
下面是某个 RAG 项目里的检索代码，作者说"加了重排，效果应该更好了"。你觉得这样加有没有用？为什么？

```python
hits = hybrid.search(question, top_k=3)                 # 混合检索取前 3 条
scores = reranker.predict([(question, h.text) for h in hits])
ranked = [h for h, s in sorted(zip(hits, scores), key=lambda p: p[1], reverse=True)]
context = ranked[:3]                                     # 取前 3 条拼进 Prompt
```

> [!success]- 答案（先自己想，再点开）
> **基本没用**。召回数和最终数都是 3：重排只是把同样 3 条**换了个顺序**，送给大模型的内容一模一样。
> 1. **救不回漏掉的块**：正确答案如果排在混合检索的第 4 名，重排根本看不到它。重排的价值在于"从较多的候选里挑出真正相关的"，前提是候选里有它。
> 2. **没有任何过滤**：没有设分数下限，3 条全部保留，不相关的也照样送进去。
>
> 改法：召回数要明显大于最终数，比如 `hybrid.search(question, top_k=20)`，重排后取前 3–5 条，再加一个分数下限，用评测集来定。
> 顺序本身也有一点作用（模型往往更重视开头的资料），但这是次要的。读 AI 代码时，看到 rerank，先找两个数：**召回了几条、最后留几条**。

## 我的作答
- 2026-11-14：「混合检索只留了前三个，重排并没有改变已有的答案」 → 对；抓住了核心：召回数 = 最终数，重排只是换顺序，送进 Prompt 的内容不变。补充：① 改法是召回明显多于最终数（如召回 20、留 3–5）；② 代码还缺分数下限，不相关的也照样送进去。

## 相关
- 前置知识：[[混合检索]]、[[Embedding]]、[[向量数据库]]、[[RAG]]
- 接着学：[[工具调用]]、[[Agentic RAG]]、[[12 评测集]]
- 在 Agent 代码中出现：[[笔记库问答：RAG 全流程]]（混合检索之后的下一步）

---
返回：[[开发名词索引]] · [[索引]]
