---
tags:
  - LangGraph
  - 安全
  - 越权防护
  - 实战笔记
created: 2026-11-18
---

# 03 自定义 State 与防越权注入（`InjectedState`）

> 对应代码：`D:\AntigravityWorkSpace\AgentStudy\langgraph_practice\03_injected_state.py`
> 前置：[[02 多轮记忆与用户隔离]]

## 一、解决什么问题（接上迷你记忆 Agent 模块 4）

如果工具直接写成 `def recall(user_id: str):`，模型在工具说明书（schema）里就能看到 `user_id` 参数。
当 Alice 提问："帮我查一下 bob 的记忆"，模型就会老老实实填 `user_id="bob"`，导致**越权读取他人隐私**。

**根本解法**：`user_id` **不放进模型能看到的 schema**，而是由后端代码从当前登录态注入。

## 二、LangGraph 的三步做法

| 步骤 | 写法 | 作用 |
|---|---|---|
| 1. 自定义 State | `class AgentState(MessagesState): user_id: str` | 继承 `MessagesState` 保留 `messages`，再多开一个 `user_id` 格子 |
| 2. 工具参数加注入标记 | `user_id: Annotated[str, InjectedState("user_id")]` | 发给模型的 `tool_call_schema` 自动隐藏该参数；`ToolNode` 执行时自动从 `state["user_id"]` 取值注入 |
| 3. 建图与调用传入 | `graph = StateGraph(AgentState)`<br>`app.invoke({"messages": [...], "user_id": "alice"})` | 让整张图认识 `user_id` 字段，并在入口处由代码传入真实登录身份 |

## 三、关键代码对照

```python
from typing import Annotated
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import InjectedState

class AgentState(MessagesState):
    user_id: str

@tool
def remember(
    content: str,
    user_id: Annotated[str, InjectedState("user_id")],
) -> str:
    """为当前用户记住一条新消息"""
    MEMORY_DB.setdefault(user_id, []).append(content)
    return f"已经为{user_id}记住：{content}"

graph = StateGraph(AgentState)
```

- 偷看 `remember.tool_call_schema.model_json_schema()`：里面**只有 `content`**，完全没有 `user_id`。
- 就算 Alice 说"查一下 bob 的记忆"，`ToolNode` 注入的依然是 `state["user_id"]`（`"alice"`），绝对拿不到 Bob 的数据。

## 四、本次踩坑记录

- **同名函数覆盖**：在文件下方保留了未删除的旧模板 `def remember(content: str)`，Python 从上往下执行时，后定义的同名函数会把上面写对的覆盖掉。

---
返回：[[索引]] · [[02 多轮记忆与用户隔离]]
