---
tags:
  - 开发名词
aliases:
  - ChromaDB
  - chromadb
created: 2026-11-14
---

# Chroma

> 一句话：Chroma（Python 包名 `chromadb`）是一个轻量的开源[[向量数据库]]，像普通 Python 库一样 `import` 就能用，数据存在本地文件夹里，适合学习、原型和中小规模的 RAG。

## 是什么
- 直觉：一个"会按意思找东西的文件柜"。每张卡片上有编号、原文、一串数字（向量）和几个标签（元数据）；你给它一串数字，它找出最接近的几张卡片，还能先按标签筛一遍。
- 准确说法：开源的嵌入式（embedded）向量数据库。默认直接运行在你的 Python 进程里，不用另外启动服务；底层用 HNSW 索引做近似最近邻搜索，元数据存在本地的 SQLite 文件里。
- 不像的地方：它不是"智能的"。找得准不准，取决于向量是哪个 [[Embedding]] 模型算的；Chroma 只负责存数字、比距离。

## 用来干什么
1. **RAG 的检索仓库**：存所有 [[Chunk]] 的向量，提问时按相似度取 top_k。笔记库问答项目的 `rag_db` 就是它（见 [[笔记库问答：RAG 全流程]]）。
2. **Agent 的长期记忆**：存历史对话、用户偏好，按当前话题召回（见 [[02 记忆]]）。
3. **按元数据管理数据**：不比相似度，只按条件取出或删除，比如"删掉 Chunk.md 的所有旧块"，用来做增量更新。
4. **快速做原型**：[[LangChain 与 LangGraph|LangChain]]、LlamaIndex 等框架的教程里最常见的默认向量库，AI 生成的 RAG 代码里经常看到它。
- 替代方案：
  - **FAISS**：只是一个算距离的库，速度快，但没有元数据过滤和持久化，要自己补。
  - **pgvector**：已经在用 PostgreSQL 时，向量和业务数据放在一起最方便。
  - **Qdrant、Milvus**：独立的服务，适合大规模、多用户的生产环境，部署更麻烦。
  - Chroma 的取舍：上手最简单，但数据量很大或者很多人同时写入时，不如专门的服务稳。

## 怎么用 / 在代码里长什么样

| 操作 | 写法 | 返回 / 说明 |
|---|---|---|
| 连接（存硬盘） | `chromadb.PersistentClient(path="./rag_db")` | 最常用 |
| 连接（只存内存） | `chromadb.EphemeralClient()` 或 `chromadb.Client()` | 程序一退出数据就没了，适合测试 |
| 连接（远程服务） | `chromadb.HttpClient(host=..., port=...)` | 连一个单独运行的 Chroma 服务 |
| 拿集合 | `get_or_create_collection(name, metadata=...)` | 相当于"一张表"；距离算法在**创建时**定下来 |
| 写入 | `upsert(ids, documents, embeddings, metadatas)` | 有这个 id 就更新，没有就插入 |
| 相似度查询 | `query(query_embeddings=[[...]], n_results, where)` | 结果是**两层列表**，`[0]` 取第 1 个问题的 |
| 按条件取 | `get(ids=... 或 where=...)` | 结果是**一层列表**，不比相似度 |
| 删除 | `delete(ids=... 或 where=...)` | 文档更新时删旧块 |
| 数量 | `count()` | 一共多少条 |

**`where` 过滤的写法**

| 想要 | 写法 |
|---|---|
| 等于 | `{"type": "content"}` |
| 在列表里 | `{"type": {"$in": ["content", "quiz"]}}` |
| 不等于 | `{"type": {"$ne": "quiz"}}` |
| 大于等于 | `{"year": {"$gte": 2025}}` |
| **同时满足两个条件** | `{"$and": [{"source": "Chunk.md"}, {"type": "quiz"}]}` |
| 满足任一条件 | `{"$or": [{...}, {...}]}` |

**新手坑：**
- **`where` 里直接写两个键会报错**：`{"source": "Chunk.md", "type": "quiz"}` 看起来很自然，但 Chroma 要求每层只能有一个条件，必须用 `$and` 包起来。实测报错 `ValueError: Expected where to have exactly one operator`。
- **`query` 和 `get` 的返回形状不一样**：`query` 是两层（`res["ids"][0]`），`get` 是一层（`got["ids"]`）。对着另一个函数的结果写 `[0]`，就会出错。
- **不传 `embeddings` 时，Chroma 会用内置的默认模型自己算**：代码能跑，但"用的是哪个模型"被藏起来了。换了环境、默认模型一变，查询结果就悄悄变差。建议像笔记库问答项目那样，自己算好向量再传进去，并把模型名记进集合的 metadata。
- **距离算法只能在建集合时设定**：没写 `hnsw:space` 时默认是 `l2`（欧氏距离），不是 cosine。之后改不了，只能删掉集合重建。
- **返回的是距离，越小越相似**（详见 [[向量数据库]] 的测验）。
- **元数据的值只能是字符串、数字、布尔值**：放列表或字典进去，在很多版本里会报错。比如想存 `tags: ["RAG", "Chunk"]`，要先拼成一个字符串。

## 小例子
```python
import chromadb

client = chromadb.PersistentClient(path="./demo_db")
col = client.get_or_create_collection(
    name="notes", metadata={"hnsw:space": "cosine", "embed_model": "toy-3d"})

col.upsert(
    ids=["Chunk.md#0", "Chunk.md#1", "Chunk.md#5", "RAG.md#0"],
    documents=["切块：把长文档切成小段", "块太小会丢上下文",
               "小测验：硬切有什么问题", "RAG：先检索再回答"],
    embeddings=[[0.9, 0.1, 0.0], [0.8, 0.3, 0.1], [0.7, 0.2, 0.3], [0.2, 0.9, 0.1]],
    metadatas=[{"source": "Chunk.md", "type": "content"}, {"source": "Chunk.md", "type": "content"},
               {"source": "Chunk.md", "type": "quiz"}, {"source": "RAG.md", "type": "content"}],
)

res = col.query(query_embeddings=[[0.85, 0.2, 0.05]], n_results=2,
                where={"type": {"$in": ["content"]}})
for cid, doc, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0]):
    print(f"{dist:.3f}  {cid}  {doc}")

got = col.get(where={"$and": [{"source": "Chunk.md"}, {"type": "quiz"}]})
print("get 结果：", got["ids"], got["documents"])

col.delete(where={"source": "Chunk.md"})
print("删除 Chunk.md 后还剩", col.count(), "块")
```
输出（已实际运行验证，chromadb 1.5.9）：
```text
0.009  Chunk.md#0  切块：把长文档切成小段
0.010  Chunk.md#1  块太小会丢上下文
get 结果： ['Chunk.md#5'] ['小测验：硬切有什么问题']
删除 Chunk.md 后还剩 1 块
```

## 逐行讲解
- **第 1 行** `import chromadb` —— 包名是 `chromadb`，不是 `chroma`。AI 代码里看到 `from langchain_chroma import Chroma`，那是 LangChain 对它的包装，底层还是这个库。
- **第 3 行** `PersistentClient(path="./demo_db")` —— 数据存进 `demo_db` 文件夹，程序重启后还在。注意 `./` 是相对于**运行命令时所在的文件夹**，不是脚本所在的文件夹。从别的目录运行，就会在别处新建一个空库。笔记库问答项目用 `Path(__file__).parent / "rag_db"`，就是为了避开这个坑。
- **第 4–5 行** `get_or_create_collection(..., metadata={...})` —— 有就拿，没有就建，脚本重复运行也不会报错。`metadata` 里放了两样东西：
  - `"hnsw:space": "cosine"`：Chroma 自己认识的设置，指定用余弦距离；
  - `"embed_model": "toy-3d"`：Chroma 不认识，只是**原样帮你存着**。我们自己约定用它记录"这个集合是用哪个模型建的"，查询前拿来核对。
  - 要注意：如果集合**已经存在**，这次传的 metadata 不会改变它的距离算法。想改，只能删掉重建。
- **第 7–14 行** `col.upsert(...)` —— 四个**长度相同、一一对应**的[[列表 list]]，第 N 个 id、原文、向量、元数据属于同一块：
  - `ids`：`"Chunk.md#0"` 这种"来源#序号"的固定编号，配合 `upsert`，重复运行也不会产生重复数据；
  - `embeddings`：这里是手写的 3 维玩具向量，真实项目里是 Embedding 模型的输出（bge-small 是 512 维）。**同一个集合里所有向量的维度必须相同**；
  - `metadatas`：每块一个[[字典 dict]]，值只用了字符串。`type` 区分正文和测验，下面靠它过滤。
- **第 16–17 行** `col.query(...)` —— 相似度检索：
  - `query_embeddings=[[...]]`：两层方括号，因为可以一次查多个问题；
  - `where={"type": {"$in": ["content"]}}`：先过滤掉测验，所以 `Chunk.md#5` 虽然向量也很接近，却不会出现在结果里。这就是"测验入库但不剧透"的做法。
- **第 18–19 行** 读结果 —— `res["ids"][0]` 里的 `[0]` 表示"第 1 个问题的结果"。用 `zip` 把 id、原文、距离三列对齐，再逐行打印。距离 0.009 和 0.010 都很小，说明非常接近。
- **第 21–22 行** `col.get(where={"$and": [...]})` —— `get` **不比相似度**，只按条件找。两个条件必须用 `$and` 把两个小字典放进列表里。返回的 `got["ids"]` 是**一层**列表，后面不要写 `[0]`。
- **第 24–25 行** `col.delete(where={"source": "Chunk.md"})` —— 按条件删掉这篇笔记的所有块，`count()` 确认只剩 `RAG.md#0`。这就是"增量更新"的关键动作：某篇笔记改了，先删掉它的旧块，再写入新块，这样不会残留过时的内容。

## 小测验
下面这段代码想取出 `Chunk.md` 里所有正文块，并打印每一块的内容。有几处问题？分别是什么？

```python
got = col.get(where={"source": "Chunk.md", "type": "content"})
for doc in got["documents"][0]:
    print(doc)
```

> [!success]- 答案（先自己想，再点开）
> 有**两处**问题：
> 1. **`where` 里直接写了两个键**。Chroma 要求每层只能有一个条件，这一行会直接报错 `ValueError: Expected where to have exactly one operator`。应改成 `where={"$and": [{"source": "Chunk.md"}, {"type": "content"}]}`。
> 2. **对 `get` 的结果多写了一个 `[0]`**。`get` 返回的是一层列表，`got["documents"]` 本身就是"所有原文"的列表；`[0]` 取出的是**第一段原文这个字符串**，`for` 再去遍历它，就会**一个字一个字地打印**，而且不会报错。两层列表加 `[0]` 是 `query` 的写法。
>
> 改后：
> ```python
> got = col.get(where={"$and": [{"source": "Chunk.md"}, {"type": "content"}]})
> for doc in got["documents"]:
>     print(doc)
> ```
> 读 AI 代码时，看到 `[0]`，先确认前面调用的是 `query` 还是 `get`。

## 我的作答
- 2026-11-14：「where 里不能有两个键，要用 %and 连接；get 返回单层列表，多了个 [0]」 → 对；两处都找到了。补充：符号是 `$and`（美元符号），不是 `%`；多写 `[0]` 的后果是取出第一段原文字符串，for 会逐字打印，而且不报错，所以比报错更隐蔽。

## 相关
- 前置知识：[[向量数据库]]、[[Embedding]]、[[Chunk]]、[[字典 dict]]、[[列表 list]]
- 接着学：[[混合检索]]、[[Rerank]]、[[余弦相似度]]
- 动手练：[[Chroma 实战练习]]
- 在 Agent 代码中出现：[[笔记库问答：RAG 全流程]]（`indexer.py`、`search_vector.py`）、[[02 记忆]]（长期记忆存储）

---
返回：[[开发名词索引]] · [[索引]]
