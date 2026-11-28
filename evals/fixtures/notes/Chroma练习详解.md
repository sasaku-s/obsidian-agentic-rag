---
tags:
  - 练习
  - Chroma
  - RAG
  - 代码详解
aliases:
  - Chroma 练习详解
created: 2026-11-19
---

# Chroma 练习详解

> 对应原题：[[Chroma 实战练习]]
> 一句话：7 道 [[Chroma]] 实战练习的**完整带注释代码 + 思路骨架 + 每一块在做什么**，可直接放进 `D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa\experiments\`，用 `note_qa\.venv\Scripts\python.exe` 运行。

---

## 准备：公共 Embedding 复用

7 道题都复用 `note_qa` 里的本地中文模型 `BAAI/bge-small-zh-v1.5`：

```python
import sys
from pathlib import Path

# 把 note_qa 目录加入模块搜索路径，才能直接 import embedder
sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query  # 存文档用 embed_docs，提问用 embed_query
```

- **为什么不偷懒省掉这几行**：如果不传 `embeddings`，Chroma 会悄悄用内置英文模型 `all-MiniLM-L6-v2` 算向量，中文检索效果差，而且换机器/升级库时模型可能变掉。

---

## 练习 1：个人笔记检索（入门）

**这题就做 4 块：**
1. 打开本地数据库和集合（设成余弦距离 `cosine`）；
2. 准备好 10 条笔记文本、元数据和固定编号；
3. 算好向量，`upsert` 存进库；
4. 拿一个问题去 `query` 前 3 条，把结果和距离打印出来。

### 完整代码（`ex1_notes.py`）

```python
# ==================== 【块 1】导入依赖与复用本地中文向量模型 ====================
import sys
from pathlib import Path
import chromadb

sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query

# ==================== 【块 2】打开本地持久化数据库和集合 ====================
# 路径锚定在当前脚本所在文件夹，不依赖你在终端哪个目录运行 python
DB_PATH = Path(__file__).parent / "ex1_db"
client = chromadb.PersistentClient(path=str(DB_PATH))

# 建集合或打开已有集合，并明确指定使用余弦距离（cosine）
col = client.get_or_create_collection(
    name="study_notes",
    metadata={"hnsw:space": "cosine"},
)

# ==================== 【块 3】准备数据（原文 + 元数据 + 固定 id） ====================
notes = [
    ("装饰器用于在不修改原函数代码的前提下增强函数功能", "python"),
    ("async 和 await 用于异步并发 IO，等待网络请求时不阻塞主线程", "python"),
    ("列表推导式可以用一行代码生成新列表，比普通 for 循环更简洁", "python"),
    ("with 语句用于自动管理资源，比如打开文件或加锁后自动释放", "python"),
    ("try except 用于捕获运行时的异常，防止整个程序直接崩溃", "python"),
    ("ReAct 循环就是让模型不断思考、调用工具、看结果，直到得出最终答案", "agent"),
    ("JSON Schema 是发给大模型的工具说明书，规定参数名和类型", "agent"),
    ("Checkpointer 配合 thread_id 可以让 Agent 记住多轮对话并隔离不同用户", "agent"),
    ("InjectedState 可以把 user_id 从模型可见的参数里隐藏，防止越权", "agent"),
    ("RAG 先从知识库检索相关片段，再交给大模型照着资料回答问题", "agent"),
]

# 把上面的元组拆成三个等长列表，一一对应
docs = [text for text, _ in notes]
metas = [{"topic": topic} for _, topic in notes]
ids = [f"note-{i}" for i in range(len(notes))]

# ==================== 【块 4】算向量并写入（upsert 防重复） ====================
# 用 upsert 写入：有则覆盖、无则新增，重复运行多少次都不会翻倍
col.upsert(
    ids=ids,
    documents=docs,
    embeddings=embed_docs(docs),
    metadatas=metas,
)
print("当前库里总条数：", col.count())  # 连续运行两次都应该是 10

# ==================== 【块 5】按问题检索最像的 3 条并打印 ====================
question = "怎么防止模型替坏人查别人的数据？"
res = col.query(
    query_embeddings=[embed_query(question)],  # 外面套一层列表，因为支持一次查多个问题
    n_results=3,
)

# 取 [0] 拿到“第 1 个问题”对应的结果列表，再用 zip 把文档和距离配对
for doc, dist in zip(res["documents"][0], res["distances"][0]):
    print(f"[distance={dist:.3f}] {doc}")
```

### 为什么这么写 & 避坑点
1. **`Path(__file__).parent / "ex1_db"`**：不要写相对路径 `"./ex1_db"`，因为你在不同目录下启动脚本时，`./` 指向的位置会变，导致建出一堆空库。
2. **`get_or_create_collection` 而不是 `create_collection`**：持久化之后，第二次运行如果还写 `create_collection` 会直接报错崩溃。
3. **固定 `ids` + `upsert`**：如果用 `uuid.uuid4()` 配 `add()`，每运行一次脚本库里就多 10 条重复数据。
4. **`res["documents"][0]`**：Chroma 支持一次传入多个问题（`query_embeddings=[q1, q2]`），所以返回结果永远是两层列表 `[[结果1, 结果2, ...]]`，只问一个问题也要用 `[0]` 解开外层。

---

## 练习 2：增量入库，不重复（实战必备）

**这题就做 4 块：**
1. 先从库里捞出旧档案（哪些文件已经存过、它们当时的内容哈希是什么）；
2. 扫描硬盘上的 `.md` 文件，哈希没变的跳过，**新增或改过的**记入待更新列表；
3. 把待更新的文件算向量并 `upsert` 覆盖进去；
4. 用集合差集找出“库里有、硬盘上已删掉”的旧记录，同步 `delete`。

### 完整代码（`ex2_incremental.py`）

```python
# ==================== 【块 1】初始化库与小工具函数 ====================
import hashlib
import sys
from pathlib import Path
import chromadb

sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query

DOCS_DIR = Path(__file__).parent / "sample_docs"
DB_PATH = Path(__file__).parent / "ex2_db"

client = chromadb.PersistentClient(path=str(DB_PATH))
col = client.get_or_create_collection("md_files", metadata={"hnsw:space": "cosine"})


def md5_text(text: str) -> str:
    """把文本转成 32 位指纹，用来判断文件内容有没有改动过。"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def sync_folder(folder: Path) -> None:
    # ==================== 【块 2】读取硬盘文件清单 + 库里旧记录 ====================
    files = sorted(folder.rglob("*.md"))
    current_ids: list[str] = []     # 记录硬盘上当前还活着的文件 id
    to_upsert_ids: list[str] = []   # 真正需要算向量并写入的 id
    to_upsert_docs: list[str] = []
    to_upsert_metas: list[dict] = []

    # 先取出库里已有记录的 id 和旧哈希，避免没改过的文件也重算向量
    existing = col.get(include=["metadatas"])
    old_hashes = {
        doc_id: meta.get("content_hash")
        for doc_id, meta in zip(existing["ids"], existing["metadatas"])
    }

    # ==================== 【块 3】比对指纹：跳过未改动的，收集新增/修改的 ====================
    for f in files:
        # 用相对路径当唯一 id（同一文件修改后路径不变，upsert 会直接覆盖旧内容）
        doc_id = f.relative_to(folder).as_posix()
        text = f.read_text(encoding="utf-8")
        content_hash = md5_text(text)
        current_ids.append(doc_id)

        # 内容哈希没变就跳过，省掉重算 Embedding 的时间
        if old_hashes.get(doc_id) == content_hash:
            continue

        to_upsert_ids.append(doc_id)
        to_upsert_docs.append(text)
        to_upsert_metas.append({"path": doc_id, "content_hash": content_hash})

    # ==================== 【块 4】只对新增/修改过的文件算向量并覆盖写入 ====================
    if to_upsert_ids:
        col.upsert(
            ids=to_upsert_ids,
            documents=to_upsert_docs,
            embeddings=embed_docs(to_upsert_docs),
            metadatas=to_upsert_metas,
        )
        print(f"新增/更新了 {len(to_upsert_ids)} 个文件")

    # ==================== 【块 5】清理硬盘上已删除的文件（集合差集） ====================
    # 库里有、但硬盘上已经没有的 id，全部删掉防止残留“幽灵数据”
    deleted_ids = list(set(existing["ids"]) - set(current_ids))
    if deleted_ids:
        col.delete(ids=deleted_ids)
        print(f"删除了 {len(deleted_ids)} 个已移除文件")

    print("同步完成，当前库内总数：", col.count())


if __name__ == "__main__":
    # 准备测试文件夹
    DOCS_DIR.mkdir(exist_ok=True)
    (DOCS_DIR / "a.md").write_text("Agent 需要工具调用和记忆。", encoding="utf-8")
    (DOCS_DIR / "b.md").write_text("RAG 先检索再生成回答。", encoding="utf-8")

    sync_folder(DOCS_DIR)  # 跑完 count == 2
```

### 为什么这么写 & 思考题答案
- **最佳组合：路径做 `id`，内容哈希放进 `metadata`**：
  - **只用路径当 `id`**：文件修改时直接 `upsert` 覆盖旧版，不会残留旧内容；但缺点是每次都要重算所有文件的向量，且文件改名时旧路径会当成“已删除”处理。
  - **只用内容哈希当 `id`**：文件内容一改，哈希就变了，`upsert` 会新增一条新记录而**不会覆盖旧记录**，导致新旧两版同时留在库里；而且两个不同文件如果内容一模一样，还会互相顶掉。
  - 所以用**路径当 `id`** 负责“定位与覆盖”，用**内容哈希放 `metadata`** 负责“判断有没有改过，没改就跳过不算向量”。
- **集合差集 `set(existing["ids"]) - set(current_ids)`**：这是同步删除最稳的写法，保证删文件后库里不留“幽灵数据”。

---

## 练习 3：元数据过滤

**这题就做 3 块：**
1. 打开库，存入 5 条带 `topic`、整数 `date`、`difficulty` 的样例笔记；
2. 提前算好提问的向量（后面 4 个查询共用这一个问题向量）；
3. 分别用 `where`（查元数据）和 `where_document`（查正文）跑通 4 种过滤查询。

### 完整代码（`ex3_metadata_filter.py`）

```python
# ==================== 【块 1】初始化库并写入带元数据的测试数据 ====================
import sys
from pathlib import Path
import chromadb

sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query

DB_PATH = Path(__file__).parent / "ex3_db"
client = chromadb.PersistentClient(path=str(DB_PATH))
col = client.get_or_create_collection("filtered_notes", metadata={"hnsw:space": "cosine"})

samples = [
    ("n1", "工具调用需要给模型传 JSON Schema", {"topic": "agent", "date": 20261118, "difficulty": 2}),
    ("n2", "LangGraph 用 StateGraph 编排状态和循环", {"topic": "agent", "date": 20261119, "difficulty": 3}),
    ("n3", "装饰器本质上是接收函数并返回新函数的工具", {"topic": "python", "date": 20261110, "difficulty": 2}),
    ("n4", "字典用键值对存数据，查找速度极快", {"topic": "python", "date": 20261101, "difficulty": 1}),
    ("n5", "Rerank 用交叉编码器对召回结果重打分", {"topic": "rag", "date": 20261116, "difficulty": 3}),
]

col.upsert(
    ids=[s[0] for s in samples],
    documents=[s[1] for s in samples],
    embeddings=embed_docs([s[1] for s in samples]),
    metadatas=[s[2] for s in samples],
)

# ==================== 【块 2】先把问题转成向量（4 个查询共用） ====================
q_vec = [embed_query("怎么用工具和图结构？")]

# ==================== 【块 3】4 种不同过滤方式的查询 ====================
# 查询 1：单条件精确匹配（只在 topic == "agent" 里找）
r1 = col.query(query_embeddings=q_vec, n_results=3, where={"topic": "agent"})
print("1. 仅 agent:", r1["ids"][0])

# 查询 2：数值范围过滤（最近 7 天，日期存成整数才能用 $gte 比大小）
r2 = col.query(query_embeddings=q_vec, n_results=3, where={"date": {"$gte": 20261112}})
print("2. 最近 7 天:", r2["ids"][0])

# 查询 3：多条件组合（必须包在 $and 列表里，不能直接写两个键值对）
r3 = col.query(
    query_embeddings=q_vec,
    n_results=3,
    where={
        "$and": [
            {"topic": {"$in": ["python", "agent"]}},
            {"difficulty": {"$gte": 2}},
        ]
    },
)
print("3. 复合条件:", r3["ids"][0])

# 查询 4：按正文关键词过滤（注意：正文过滤用的是 where_document，不是 where）
r4 = col.query(
    query_embeddings=q_vec,
    n_results=3,
    where_document={"$contains": "工具"},
)
print("4. 正文含'工具':", r4["ids"][0])
```

### 为什么这么写 & 避坑点
1. **日期存成整数 `20261118`**：Chroma 的 `$gte` / `$lte` 大小比较只能用于数字，存成字符串 `"2026-11-18"` 是没法比大小的。
2. **多条件必须包在 `{"$and": [...]}` 里**：直接写成 `{"topic": ..., "difficulty": ...}` 会报 `ValueError`。
3. **`where` 管元数据，`where_document` 管正文**：不要混在一起写。
4. **为什么结果数可能少于 `n_results`**：因为 Chroma 是**先按过滤条件筛出候选集，再在候选集里找前 `n_results` 条**。比如符合条件的只有 2 条，哪怕 `n_results=3` 也只会返回 2 条。

---

## 练习 4：给 Agent 做长期记忆工具（核心）

**这题就做 3 块：**
1. 打开记忆库；
2. 写 `remember` 工具：用 `user_id + content` 算哈希当 id，带上 `user_id` 和时间戳 `upsert` 进去；
3. 写 `recall` 工具：用 `where={"user_id": user_id}` 隔离查询，再过滤掉 `dist > max_distance` 的结果，打包成干净的字典列表返回。

### 完整代码（`ex4_agent_memory.py`）

```python
# ==================== 【块 1】初始化记忆库 ====================
import hashlib
import sys
import time
from pathlib import Path
import chromadb

sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query

DB_PATH = Path(__file__).parent / "ex4_memory_db"
client = chromadb.PersistentClient(path=str(DB_PATH))
col = client.get_or_create_collection("agent_memory", metadata={"hnsw:space": "cosine"})


# ==================== 【块 2】记忆写入工具：去重 + 标明归属用户 ====================
def remember(user_id: str, content: str, kind: str = "fact") -> str:
    """存入一条长期记忆（同用户同内容自动去重）。"""
    # 用 user_id + content 生成确定性 id：Alice 和 Bob 就算记住同一句话也不会冲突，同一人重复记只存一条
    mem_id = hashlib.md5(f"{user_id}:{content}".encode("utf-8")).hexdigest()
    col.upsert(
        ids=[mem_id],
        documents=[content],
        embeddings=embed_docs([content]),
        metadatas=[{
            "user_id": user_id,
            "kind": kind,
            "created_at": int(time.time()),  # 整数时间戳，方便以后按时间过滤
        }],
    )
    return f"已记住：{content}"


# ==================== 【块 3】记忆召回工具：用户隔离 + 距离阈值过滤 + 清洗格式 ====================
def recall(
    user_id: str,
    query: str,
    k: int = 3,
    max_distance: float = 0.5,
) -> list[dict]:
    """按语义召回当前用户的相关记忆，并过滤掉不相关的远距离结果。"""
    # 1）只查当前 user_id 名下的记忆，绝对不能漏掉 where
    res = col.query(
        query_embeddings=[embed_query(query)],
        n_results=k,
        where={"user_id": user_id},
    )

    # 2）只保留距离 <= max_distance 的结果，并整理成干净的字典列表喂给模型
    memories = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        if dist <= max_distance:
            memories.append({
                "content": doc,
                "kind": meta["kind"],
                "distance": round(dist, 3),
                "created_at": meta["created_at"],
            })
    return memories


# ==================== 【块 4】验收测试：重复写入、跨用户隔离、无关问题拦截 ====================
if __name__ == "__main__":
    print(remember("alice", "我喜欢喝冰美式", kind="preference"))
    print(remember("alice", "我喜欢喝冰美式", kind="preference"))  # 重复记住，count 不翻倍
    print("当前记忆总数:", col.count())

    print("Bob 查:", recall("bob", "我喜欢喝什么"))          # []，完全隔离
    print("Alice 查饮料:", recall("alice", "我爱喝啥饮料"))   # 命中冰美式
    print("Alice 查天气:", recall("alice", "今天天气怎么样")) # []，被 max_distance=0.5 挡掉
```

### 为什么这么写 & 考察点
1. **单 Collection + `where={"user_id": ...}` vs 一人一个 Collection**：
   - **单 Collection + `where`（本例做法）**：管理简单、只有一个索引对象、方便后续做全局清理；但**每次 `query` 都绝对不能漏写 `where={"user_id": user_id}`**，漏写就是严重越权。
   - **一人一个 Collection**：物理隔离更彻底，不会因漏写 `where` 串库；但用户上万时，文件夹数量和内存句柄会爆炸。实际中小规模可用后者，中大规模常用前者（配合 `InjectedState` 由代码强制注入 `user_id`）。
2. **`mem_id = md5(f"{user_id}:{content}")`**：一定要把 `user_id` 拼进哈希里，否则 Alice 记一句“我是北京人”，Bob 也记一句“我是北京人”，就会互相覆盖或把 `user_id` 改成后者的。
3. **返回值用结构化字典列表**：如果直接把整段原始 `res` 丢给大模型，里面夹杂大量冗余字段和远距离垃圾数据；清洗成 `content`、`kind`、`distance`、`created_at` 再给模型，既省 Token 又减少幻觉。

---

## 练习 5：文档切块 + 简易 RAG

**这题就做 3 块：**
1. `chunk_text`：用滑动窗口把长文章切成 300 字一块，每块重叠 50 字；
2. `index_document`：给每块贴上 `source` 和 `chunk_index` 序号，算向量存入库；
3. `retrieve_context`：先按意思 `query` 出最像的块 →（选做）用 `col.get` 把命中的前一块/后一块也捞出来 → 按 `chunk_index` 从小到大排好顺序拼成 Prompt 上下文。

### 完整代码（`ex5_chunk_and_rag.py`）

```python
# ==================== 【块 1】初始化知识库 ====================
import sys
from pathlib import Path
import chromadb

sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query

DB_PATH = Path(__file__).parent / "ex5_rag_db"
client = chromadb.PersistentClient(path=str(DB_PATH))
col = client.get_or_create_collection("long_doc", metadata={"hnsw:space": "cosine"})


# ==================== 【块 2】滑动窗口切块（带重叠，防句子被腰斩） ====================
def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """按固定长度切块，相邻两块保留 overlap 个字的重叠。"""
    chunks = []
    step = chunk_size - overlap  # 每次窗口向前滑动的步长（300 - 50 = 250）
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        # 已经滑到文章末尾就提前结束，避免末尾重复切出极短碎片
        if start + chunk_size >= len(text):
            break
    return chunks


# ==================== 【块 3】切块入库（记录 source 和 chunk_index 序号） ====================
def index_document(source_name: str, text: str) -> None:
    pieces = chunk_text(text, chunk_size=300, overlap=50)
    ids = [f"{source_name}#chunk-{i}" for i in range(len(pieces))]
    metas = [{"source": source_name, "chunk_index": i} for i in range(len(pieces))]
    col.upsert(ids=ids, documents=pieces, embeddings=embed_docs(pieces), metadatas=metas)


# ==================== 【块 4】检索 + 前后块扩展 + 按原文顺序拼接 ====================
def retrieve_context(query: str, top_k: int = 3, expand_neighbors: bool = True) -> str:
    # 1）先按相似度找最相关的 top_k 块
    res = col.query(query_embeddings=[embed_query(query)], n_results=top_k)
    hit_metas = res["metadatas"][0]

    # 2）（选做）上下文扩展：收集命中块的序号，以及它的前一块（idx-1）、后一块（idx+1）
    needed_pairs = set()
    for meta in hit_metas:
        src, idx = meta["source"], meta["chunk_index"]
        needed_pairs.add((src, idx))
        if expand_neighbors:
            if idx > 0:
                needed_pairs.add((src, idx - 1))
            needed_pairs.add((src, idx + 1))

    # 3）按 source 和 chunk_index 用 get 精确捞出这些块（这里演示单文档）
    source_name = hit_metas[0]["source"]
    target_indices = sorted({idx for src, idx in needed_pairs if src == source_name})
    got = col.get(
        where={
            "$and": [
                {"source": source_name},
                {"chunk_index": {"$in": target_indices}},
            ]
        }
    )

    # 4）按 chunk_index 从小到大排好顺序，保证拼出来的上下文语序连贯
    items = sorted(
        zip(got["metadatas"], got["documents"]),
        key=lambda x: x[0]["chunk_index"],
    )
    return "\n\n".join(
        f"[来源: {m['source']} 第{m['chunk_index']}块]\n{doc}"
        for m, doc in items
    )
```

### 为什么这么写 & 考察点
1. **为什么要重叠（`overlap=50`）**：防止一句完整的话刚好卡在 300 字边界被腰斩，导致检索时谁也搜不到。
2. **为什么要记录 `chunk_index` 并排序**：`query()` 返回的顺序是“按相似度从高到低”，如果直接按检索顺序拼进 Prompt，文章第 8 块可能排在第 2 块前面，大模型读起来逻辑是乱的；按 `chunk_index` 重新排好序再拼，阅读体验和理解准确度都会明显提升。
3. **上下文扩展（`idx - 1` / `idx + 1`）**：解决“小块适合精准检索、但信息量不够回答”的矛盾。用 `get` 按编号直接捞相邻块，注意去重（用 `set`）。

---

## 练习 6：挑毛病（AI 生成代码排雷）

**这题就看 3 块：**
1. **建库那两行**：有没有持久化？二次运行会不会崩溃？
2. **存记忆那几行**：id 会不会重复？元数据里有没有塞列表或 `None`？
3. **查记忆那几行**：有没有按 `user_id` 隔离？有没有取 `[0]`？距离方向写反了没？有没有传中文向量？

### 坏代码逐行排雷对照

```python
import chromadb, uuid

# 【块 1：建库阶段】
client = chromadb.Client()                    # 坑1：内存模式，程序一关记忆全丢
col = client.create_collection("memory")      # 坑2：改成持久化后，第二次运行直接报错

# 【块 2：存入阶段】
def remember(text, user_id, tags):
    col.add(
        ids=[str(uuid.uuid4())],              # 坑3：随机id，同一句话存两次变两条重复记录
        documents=[text],
        metadatas=[{
            "user_id": user_id,
            "tags": tags,                     # 坑4：Chroma 元数据不支持列表，部分版本直接报错
            "note": None,                     # 坑5：元数据值为 None 会报错或行为异常
        }],
    )

# 【块 3：召回阶段】
def recall(query, user_id):
    # 坑9：没传 embeddings，偷偷用默认英文模型算中文
    res = col.query(query_texts=[query], n_results=3)  # 坑6：没写 where={"user_id": user_id}，严重越权！
    # 坑7：res["documents"] 是两层列表，没写 [0] 会把列表和 0.8 比较报 TypeError
    # 坑8：把距离当相似度，s > 0.8 留下的反而是最不相关的结果
    best = [d for d, s in zip(res["documents"], res["distances"]) if s > 0.8]
    return best
```

### 修复后的正确版本

```python
# ==================== 【块 1】持久化建库 + 复用中文模型 ====================
import hashlib
import sys
from pathlib import Path
import chromadb

sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query

client = chromadb.PersistentClient(path=str(Path(__file__).parent / "mem_db"))
col = client.get_or_create_collection("memory", metadata={"hnsw:space": "cosine"})


# ==================== 【块 2】固定 id 去重 + 合法元数据 + 算好向量写入 ====================
def remember(text: str, user_id: str, tags: list[str]) -> None:
    mem_id = hashlib.md5(f"{user_id}:{text}".encode("utf-8")).hexdigest()
    col.upsert(
        ids=[mem_id],
        documents=[text],
        embeddings=embed_docs([text]),
        metadatas=[{"user_id": user_id, "tags": ",".join(tags)}],  # 列表转成逗号拼接字符串，删掉 None
    )


# ==================== 【块 3】用户隔离 + 解开 [0] + 保留近距离结果 ====================
def recall(query: str, user_id: str, max_distance: float = 0.5) -> list[str]:
    res = col.query(
        query_embeddings=[embed_query(query)],
        n_results=3,
        where={"user_id": user_id},
    )
    return [
        doc
        for doc, dist in zip(res["documents"][0], res["distances"][0])
        if dist <= max_distance
    ]
```

---

## 练习 7：评估检索效果（进阶）

**这题就做 3 块：**
1. 准备好一组固定的 `{问题: 正确答案所在块编号}` 评测集；
2. 写一个 `eval_config` 函数：按传入的参数（`chunk_size`、距离算法 `space`）临时建干净库 → 切块入库 → 逐题跑完算出 `Hit@3`；
3. 用循环把 4 组配置全跑一遍，打印对比表。

### 完整代码（`ex7_eval_hit_at_3.py`）

```python
# ==================== 【块 1】定义固定评测集与切块工具函数 ====================
import sys
from pathlib import Path
import chromadb

sys.path.insert(0, r"D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa")
from embedder import embed_docs, embed_query

# 1. 准备测试集：{问题: 正确答案所在的 chunk_index}
EVAL_PAIRS = {
    "装饰器能用来干嘛？": 0,
    "async 和 await 的作用是什么？": 1,
    "怎么用一行代码生成列表？": 2,
    "with 语句有什么好处？": 3,
    "程序出错怎么兜底不崩溃？": 4,
    # ... 实际练习时写满 10 题
}


def chunk_text(text: str, chunk_size: int, overlap: int = 50) -> list[str]:
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break
    return chunks


# ==================== 【块 2】单组配置评测函数：建临时库 -> 入库 -> 算 Hit@3 ====================
def eval_config(full_text: str, chunk_size: int, space: str) -> float:
    """用指定切块大小和距离算法建临时库，跑完评测集返回 Hit@3。"""
    # 1）评测脚本每次都在内存里从头建临时集合，保证对比实验互相干净隔离
    client = chromadb.Client()
    col = client.create_collection(
        name=f"eval_{chunk_size}_{space}",
        metadata={"hnsw:space": space},
    )

    # 2）按本组参数的 chunk_size 切块并入库
    pieces = chunk_text(full_text, chunk_size=chunk_size, overlap=50)
    col.add(
        ids=[f"c-{i}" for i in range(len(pieces))],
        documents=pieces,
        embeddings=embed_docs(pieces),
        metadatas=[{"chunk_index": i} for i in range(len(pieces))],
    )

    # 3）逐题查询 top-3，看正确答案的 chunk_index 在不在里面
    hits = 0
    for question, expected_idx in EVAL_PAIRS.items():
        res = col.query(query_embeddings=[embed_query(question)], n_results=3)
        top3_indices = [m["chunk_index"] for m in res["metadatas"][0]]
        if expected_idx in top3_indices:
            hits += 1

    return hits / len(EVAL_PAIRS)


# ==================== 【块 3】批量跑多组配置，打印量化对比表 ====================
if __name__ == "__main__":
    sample_text = Path(r"D:\AntigravityWorkSpace\ObsidianNotions\SomeStudy\07 开发名词\RAG.md").read_text(encoding="utf-8")

    configs = [
        (200, "cosine"),
        (400, "cosine"),
        (800, "cosine"),
        (400, "l2"),
    ]
    print("| chunk_size | space  | Hit@3 |")
    print("|------------|--------|-------|")
    for c_size, space in configs:
        score = eval_config(sample_text, c_size, space)
        print(f"| {c_size:<10} | {space:<6} | {score:.1%} |")
```

### 为什么这么写 & 考察点
1. **每次实验用内存 `chromadb.Client()` 重建临时库**：对比不同 `chunk_size` 或距离度量时，如果往同一个持久化库里写，旧块会污染新实验的结果。
2. **注意 `EVAL_PAIRS` 的边界**：当 `chunk_size` 改变时，同一句话所在的 `chunk_index` 会跟着变。在真实评测里，更稳妥的做法不是记 `chunk_index`，而是记**“答案必须包含哪句关键词”**或**“来自哪篇笔记的哪一小节（`section`）”**，这样切块大小怎么调，评测集都不用重写。

---
返回：[[Chroma 实战练习]] · [[索引]]
