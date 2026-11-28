---
tags:
  - 练习
  - Chroma
  - RAG
  - agent/记忆
aliases:
  - Chroma 练习
  - 向量库练习
created: 2026-11-15
---

# Chroma 实战练习

> 一句话：7 道围绕 Agent 场景的 [[Chroma]] 练习，从"存进去、查出来"到"给 Agent 做记忆工具"，再到"挑 AI 代码的毛病"和"用数据评估效果"。

**这篇怎么用**
- 先过一遍 [[Chroma]] 名词笔记里的速查表和新手坑，这里不再重复 API。
- 每题都有：**场景 → 要求 → 验收标准 → 考察点**。考察点就是以后读 AI 代码时要盯住的地方。
- 提示和答案默认折叠，先自己想，再点开。
- 做完一题就在「我的作答」里记一句，然后把代码发给 Claude 审（按"结构、为什么这么写、潜在问题"三点看）。
- 代码建议放在 `D:\ClaudeWorkSpace\SelfStudy\note_qa\experiments\` 下，一题一个文件，比如 `ex1_notes.py`。
- **完整代码与逐块解析参考**：[[Chroma练习详解]]

## 进度

- [ ] 练习 1：个人笔记检索
- [ ] 练习 2：增量入库，不重复
- [ ] 练习 4：给 Agent 做长期记忆工具
- [ ] 练习 6：挑毛病
- [ ] 练习 3：元数据过滤
- [ ] 练习 5：文档切块 + 简易 RAG
- [ ] 练习 7：评估检索效果

建议按上面的顺序做：前 4 道（1、2、4、6）覆盖了 Agent 里 80% 的 Chroma 用法，后 3 道偏 RAG。

```mermaid
flowchart LR
    E1[1 存与查] --> E2[2 不重复]
    E2 --> E4[4 记忆工具]
    E4 --> E6[6 挑毛病]
    E6 --> E3[3 过滤]
    E3 --> E5[5 切块 RAG]
    E5 --> E7[7 评估]
```

---

## 准备：向量用谁算

`note_qa` 项目里已经有本地中文模型 `BAAI/bge-small-zh-v1.5`，直接复用它，**自己算好向量再传给 Chroma**：

```python
import sys
sys.path.insert(0, r"D:\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query   # 存文档用 embed_docs，提问用 embed_query

col.upsert(ids=..., documents=texts, embeddings=embed_docs(texts), metadatas=...)
res = col.query(query_embeddings=[embed_query("问题")], n_results=3)
```

> [!warning] 为什么不用 Chroma 自带的模型
> 不传 `embeddings` 时，Chroma 会用内置的默认模型 `all-MiniLM-L6-v2`。这个模型主要针对英文，处理中文效果一般，而且"用的是哪个模型"被藏起来了。详见 [[Chroma]] 的新手坑和 [[Embedding]]。

---

## 练习 1：个人笔记检索（入门）

**场景**：自己写 10 条学习笔记，比如"装饰器用于给函数加功能"、"async 用于并发 IO"。

**要求**
- 用 `PersistentClient` 建库，用 `get_or_create_collection` 建集合，距离设为 cosine。
- 存入这 10 条，每条带元数据 `{"topic": "python"}` 或 `{"topic": "agent"}`。
- 输入一个问题，打印最相关的 3 条，以及每条的 **distance**。

**验收**
- [ ] 连续运行两次都不报错，第二次数据仍在，`count()` 仍是 10，没有翻倍
- [ ] 能说清楚为什么取结果要写 `res["documents"][0]`，而不是 `res["documents"]`

**考察点**：持久化和内存模式的区别、`create_collection` 和 `get_or_create_collection` 的区别、`query` 返回两层列表。

> [!tip]- 提示
> - 路径用 `Path(__file__).parent / "ex_db"`，不要写 `"./ex_db"`（原因见 [[Chroma]] 逐行讲解第 3 行）。
> - 想让第二次运行不翻倍，id 要固定，比如 `"note-0"`、`"note-1"`，并且用 `upsert`。

### 我的作答
-

---

## 练习 2：增量入库，不重复（实战必备）

**场景**：Agent 定期扫描一个文件夹，把里面的 `.md` 文件存进向量库。

**要求**
- id 不用随机的 `uuid`，改用**文件路径**或**内容哈希**（`hashlib.md5`）。
- 用 `upsert` 代替 `add`。
- 某个文件被修改后，重新运行，库里应该是新内容，旧内容不能残留。
- 某个文件被删除后，库里对应的记录也要删掉。

**验收**
- [ ] 连续运行 3 次，`col.count()` 始终等于文件数
- [ ] 改一个文件、删一个文件后再运行，查询结果跟着变

**考察点**：**id 的设计决定了数据能不能去重和更新**，这是 AI 生成代码里最常出错的地方。

**思考题**：用"路径"当 id 和用"内容哈希"当 id，各有什么代价？（提示：文件改名、两个文件内容相同时分别会怎样？）

> [!tip]- 提示
> - 删除同步：先 `col.get()` 拿到库里所有 id，再和当前文件列表做**差集**（[[元组 tuple 与集合 set]] 里的 `-`），差出来的就是要删的。
> - 对照真实项目：[[笔记库问答：RAG 全流程]] 里 `indexer.py` 是怎么做增量更新的。

### 我的作答
-

---

## 练习 3：元数据过滤

**场景**：笔记有三个字段：`topic`、`date`（存成整数，如 `20261115`）、`difficulty`（1～3）。

**要求**：分别实现下面 4 个查询。
1. 只在 `topic == "agent"` 的笔记里做语义搜索
2. 最近 7 天的笔记（`$gte`）
3. `topic` 是 python 或 agent，**并且** `difficulty >= 2`（`$and` + `$in`）
4. 正文包含"工具"两个字：`where_document={"$contains": "工具"}`

**验收**
- [ ] 4 个查询都能跑通
- [ ] 能解释：结果数量为什么可能少于 `n_results`

**考察点**：`where` 管元数据，`where_document` 管正文，两者是分开的。日期存成 `"2026-11-15"` 这样的字符串，就没法用 `$gte` 比大小。

> [!tip]- 提示
> 两个条件同时满足时，必须写 `{"$and": [{...}, {...}]}`，不能把两个键放在同一个字典里。这个坑在 [[Chroma]] 的小测验里考过。

### 我的作答
-

---

## 练习 4：给 Agent 做长期记忆工具（核心）

**场景**：把 Chroma 封装成 Agent 可以调用的两个工具，对应 [[02 记忆]] 里的长期记忆。

**要求**

```python
def remember(user_id: str, content: str, kind: str = "fact") -> str: ...
def recall(user_id: str, query: str, k: int = 3, max_distance: float = 0.5) -> list[dict]: ...
```

- 不同 `user_id` 之间的记忆**完全隔离**。
- `recall` 要过滤掉距离太远的结果（宁可不返回，也不要返回无关记忆）。
- 返回结构化数据：`[{"content": ..., "kind": ..., "distance": ..., "created_at": ...}]`。
- 同一用户把同一句话 remember 两次，库里只存一条。

**验收**
- [ ] 用户 A 存"我喜欢喝美式"，用户 B 问"我喜欢喝什么"，B 查不到
- [ ] A 问"我爱喝啥饮料"能查到；问"今天天气怎么样"查不到（被阈值挡掉）
- [ ] remember 同一句话两次，`count()` 只加 1

**考察点**
- **多租户隔离**：用 `where={"user_id": ...}` 过滤，还是一个用户一个 collection？各有什么利弊？（联系 [[04 多用户]]）
- **阈值怎么定**：0.5 是拍脑袋定的，要多试几句话、看实际距离再调。
- **工具返回值**：要设计成适合喂给 LLM 的格式（联系 [[Toolbox.call：拿工具并执行]]）。

> [!tip]- 提示
> - 去重用固定 id：`md5(f"{user_id}:{content}")`。
> - `created_at` 用整数时间戳，以后才能按时间过滤。
> - 函数签名里的 `-> list[dict]` 看不懂的话，见 [[类型标签（类型注解）]]。

### 我的作答
-

---

## 练习 5：文档切块 + 简易 RAG

**场景**：找一篇 3000 字以上的长文，做成问答知识库。

**要求**
- 自己写切块函数：每块约 300 字，相邻两块重叠 50 字（见 [[Chunk]]）。
- 元数据记录 `source` 和 `chunk_index`。
- 检索 top-3 后，按 `chunk_index` 排序，拼成一段上下文，格式类似 `[来源: xxx 第2块]\n...`。
- 选做：命中某块时，把它前后相邻的块也取出来（用 `col.get(where=...)`），这叫"上下文扩展"。

**验收**
- [ ] 问 3 个问题，人工判断拼出来的上下文是否足够回答

**考察点**：块大小和重叠的取舍（块太大，检索不精准；块太小，上下文不完整）。思考：为什么要记录 `chunk_index`？

> [!tip]- 提示
> 可以直接对照 `note_qa/chunker.py`，看看它是按什么切的，和你"按字数硬切"有什么不同。

### 我的作答
-

---

## 练习 6：挑毛病（最贴合学习目标）

下面是一段"AI 生成"的 Agent 记忆代码，**里面至少藏了 7 个问题**。逐个找出来，说明会导致什么后果，以及该怎么改。

```python
import chromadb, uuid

client = chromadb.Client()
col = client.create_collection("memory")

def remember(text, user_id, tags):
    col.add(
        ids=[str(uuid.uuid4())],
        documents=[text],
        metadatas=[{"user_id": user_id, "tags": tags, "note": None}],
    )

def recall(query, user_id):
    res = col.query(query_texts=[query], n_results=3)
    best = [d for d, s in zip(res["documents"], res["distances"]) if s > 0.8]
    return best
```

提示方向：持久化、重复运行、id 设计、元数据类型、用户隔离、返回值结构、距离的含义、嵌入模型。

可以对照 [[读代码五步法与靠谱清单]] 来找。

> [!tip] 读结果的口诀
> `query` 的结果是"问题 × 结果"两层：外层格数 = 问了几个问题，每格条数 = `n_results`。**先 `[第几个问题]`，再遍历。** `get` 不涉及问题，只有一层。

> [!success]- 参考答案（先自己找，再点开）
> | # | 位置 | 问题 | 后果 | 改法 |
> |---|---|---|---|---|
> | 1 | `chromadb.Client()` | 内存模式 | 程序重启，记忆全部丢失 | `PersistentClient(path=Path(__file__).parent / "mem_db")` |
> | 2 | `create_collection` | 集合已存在时会报错 | 改成持久化后，第二次运行直接崩溃 | `get_or_create_collection` |
> | 3 | `uuid.uuid4()` | 每次都是新 id | 同一句话存多次，召回结果全是重复内容 | `md5(f"{user_id}:{text}")` + `upsert` |
> | 4 | `"tags": tags` | 元数据放了列表 | 很多版本会报错 | 拼成字符串：`",".join(tags)` |
> | 5 | `"note": None` | 元数据值是 `None` | 不同版本表现不一，有的报错；本身也没意义 | 去掉这个键 |
> | 6 | `query` 没写 `where` | **没有按用户过滤** | A 的记忆会被 B 查到，**隐私泄露**。最严重的一个，而且不报错 | `where={"user_id": user_id}` |
> | 7 | `zip(res["documents"], ...)` | 没取 `[0]` | zip 的是外层，`d` 和 `s` 各是一整个列表；接着 `s > 0.8` 拿列表比数字，报 `TypeError` | `res["documents"][0]`、`res["distances"][0]` |
> | 8 | `if s > 0.8` | 把距离当成相似度 | 距离越小越相似，这里留下的反而是**最不相关**的 | 集合设 cosine，改成 `s <= max_distance` |
> | 9 | `query_texts` + 没传嵌入 | 用 Chroma 默认英文模型处理中文 | 召回质量差，而且换环境可能悄悄变 | 存和查都自己算：`embed_docs` / `embed_query` |
>
> **规律**：第 6、8 条都**不报错**，代码能跑、结果是错的，这是最危险的一类。第 7 条反而会报错，至少能被发现。读 AI 代码时，"能跑"不等于"对"。

### 我的作答
-

---

## 练习 7：评估检索效果（进阶）

**要求**
- 基于练习 5 的知识库，手写 10 个"问题 → 正确答案所在 `chunk_index`"的测试对。
- 计算 **Hit@3**：正确块出现在 top-3 里的比例。
- 用 3 种配置对比，把结果列成表：
  - 块大小 200 / 400 / 800，或者
  - `l2` 距离 vs `cosine` 距离

**验收**
- [ ] 能根据数据说出"哪个配置更好、为什么"，而不是凭感觉

**考察点**：判断 AI 写的 RAG 好不好，最终靠评估集，不是靠代码写得漂不漂亮。思路和 [[12 评测集]] 一样：**固定一组问题，每次改动都跑一遍，证明是变好了而不是变坏了。**

> [!tip]- 提示
> 测试对可以用字典存：`{"装饰器能做什么": 3, ...}`。Hit@3 就是"命中个数 ÷ 总题数"。

### 我的作答
-

---

## 相关
- 前置知识：[[Chroma]]、[[向量数据库]]、[[Embedding]]、[[Chunk]]、[[RAG]]
- 接着学：[[混合检索]]、[[Rerank]]
- 对照的真实代码：[[笔记库问答：RAG 全流程]]（`note_qa`）、[[02 记忆]]、[[04 多用户]]、[[12 评测集]]
- 读代码方法：[[读代码五步法与靠谱清单]]

---
返回：[[索引]]
