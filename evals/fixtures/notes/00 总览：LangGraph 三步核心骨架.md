---
tags:
  - LangGraph
  - 总览
  - 实战笔记
created: 2026-11-18
---

# 00 总览：LangGraph 三步核心骨架

把前 3 关串起来，就已经是一个**能调工具、有记忆、多用户隔离、且防越权**的完整单 Agent 骨架了。

## 一、三步拼图总览

| 关卡 | 核心能力 | 关键 API | 解决什么问题 | 笔记 |
|---|---|---|---|---|
| 第 1 关 | 思考与行动循环 | `@tool`、`bind_tools`、`StateGraph`、`ToolNode`、`tools_condition` | 把手写 `for` 循环变成节点 + 条件边闭环 | [[01 最小 ReAct 循环]] |
| 第 2 关 | 记忆与用户隔离 | `compile(checkpointer=InMemorySaver())`、`thread_id` | 连续多轮不失忆，不同用户不串台 | [[02 多轮记忆与用户隔离]] |
| 第 3 关 | 状态扩展与防越权 | `class AgentState(MessagesState)`、`InjectedState` | 把 `user_id` 从模型 schema 隐藏，由代码注入 | [[03 自定义 State 与防越权注入]] |

## 二、合体后的最小完整骨架（背下这 25 行就能自己写）

```python
from typing import Annotated
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition, InjectedState
from langgraph.checkpoint.memory import InMemorySaver

# 1. 状态（第 3 关）
class AgentState(MessagesState):
    user_id: str

# 2. 工具（第 1 关 + 第 3 关注入）
@tool
def remember(content: str, user_id: Annotated[str, InjectedState("user_id")]) -> str:
    """记住一条信息。"""
    return f"已为 {user_id} 记住：{content}"

tools = [remember]
llm = ChatOpenAI(...).bind_tools(tools)

# 3. 节点 + 图（第 1 关 + 第 2 关存档）
def call_model(state: AgentState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(AgentState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")

app = graph.compile(checkpointer=InMemorySaver())

# 4. 调用（第 2 关 thread_id + 第 3 关 user_id）
app.invoke(
    {"messages": [("user", "帮我记住明天开会")], "user_id": "alice"},
    config={"configurable": {"thread_id": "alice"}},
)
```

## 三、三关踩坑速查

1. `@tool` 函数必须写 `"""docstring"""`，否则报 `ValueError`。
2. `bind_tools()` 不原地修改，必须用新变量接住返回值。
3. 节点名要和边里的字符串完全一致（`"tools"` 别写成 `"tool"`）。
4. `checkpointer` + 同一个 `thread_id` 缺一不可；它只管存档不管排队，并发仍需外部加锁。
5. 改代码时别把旧模板同名函数留在下面，后定义的会覆盖上面的。

---
返回：[[索引]]
