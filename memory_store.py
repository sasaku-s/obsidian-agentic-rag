"""
【模块 4：长期记忆模块 memory_store.py】
独立于 Obsidian 知识库的 Chroma 集合，专门存放跨会话的用户个人事实与偏好。

核心安全设计（对应 Chroma 练习 4 & 6）：
- 记忆 id = md5(f"{user_id}:{content}")，同用户同内容自动去重，不同用户不冲突
- 每次查询/清空都强制带 where={"user_id": user_id}，严格多租户隔离
- 超过 MEMORY_MAX_DISTANCE 的远距离结果直接丢弃，宁缺毋滥
"""

import hashlib
import time

import chromadb

from config import CHROMA_DIR, MEMORY_MAX_DISTANCE, MEMORY_TOP_K
from embedder import embed_docs, embed_query

COLLECTION_NAME = "agent_long_term_memory"


# ==================== 【块 1】打开长期记忆集合 ====================
def get_memory_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ==================== 【块 2】写入长期记忆（自动去重） ====================
def remember(user_id: str, content: str, kind: str = "fact") -> str:
    """存入一条用户长期记忆；同一用户重复记住同一句话时自动覆盖不翻倍。"""
    col = get_memory_collection()
    # 必须把 user_id 拼进哈希，否则不同用户记同一句话会互相覆盖
    mem_id = hashlib.md5(f"{user_id}:{content}".encode("utf-8")).hexdigest()
    col.upsert(
        ids=[mem_id],
        documents=[content],
        embeddings=embed_docs([content]),
        metadatas=[{
            "user_id": user_id,
            "kind": kind,
            "created_at": int(time.time()),  # 存整数时间戳，方便以后按时间范围过滤
        }],
    )
    return f"已为 {user_id} 记住：{content}"


# ==================== 【块 3】按语义召回当前用户的长期记忆 ====================
def recall(
    user_id: str,
    query: str,
    k: int = MEMORY_TOP_K,
    max_distance: float = MEMORY_MAX_DISTANCE,
) -> list[dict]:
    """只检索当前 user_id 的记忆，过滤掉距离太远的无关条目。"""
    col = get_memory_collection()

    # 先检查该用户到底有几条记忆；如果为 0 直接返回，避免 Chroma 在候选数为 0 时报错
    user_records = col.get(where={"user_id": user_id})
    user_count = len(user_records["ids"])
    if user_count == 0:
        return []

    res = col.query(
        query_embeddings=[embed_query(query)],
        n_results=min(k, user_count),
        where={"user_id": user_id},  # 多租户严格隔离：绝不能漏写！
    )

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


# ==================== 【块 4】清空当前用户的全部记忆（高危操作底层函数） ====================
def forget_all(user_id: str) -> int:
    """只删除当前 user_id 的记忆，返回删除的条数。"""
    col = get_memory_collection()
    got = col.get(where={"user_id": user_id})
    ids_to_delete = got["ids"]
    if ids_to_delete:
        col.delete(ids=ids_to_delete)
    return len(ids_to_delete)
