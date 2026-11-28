---
tags:
  - LangGraph
  - 生产架构
  - interrupt
  - 实战笔记
created: 2026-11-18
---

# 04 生产级最小 Agent 完整模板

> 对应代码：`D:\AntigravityWorkSpace\AgentStudy\langgraph_practice\04_production_minimal.py`
> 前置：[[00 总览：LangGraph 三步核心骨架]]

## 一、生产级必须补齐的 5 块拼图

在前面 3 关"能跑通、有记忆、防越权"的基础上，生产环境还要补上 **5 道保险**：

| 模块 | 写法 | 解决什么生产问题 |
|---|---|---|
| 1. 模型超时与重试 | `ChatOpenAI(..., timeout=30.0, max_retries=2)` | 外部 API 卡死时不会无限挂起拖垮服务 |
| 2. 防爆 Token + 系统指令 | `[SYSTEM_PROMPT, *state["messages"][-20:]]` | 限制单次上下文长度（正式项目可换滚动摘要压缩） |
| 3. 高危操作人工审批 | `approved = interrupt({...})` + `Command(resume=...)` | 删库/清空等危险操作先暂停存档，确认后再恢复 |
| 4. 异常兜底 + 步数上限 | `ToolNode(tools, handle_tool_errors=True)` + `recursion_limit: 10` | 工具报错不崩整个服务；模型死循环最多跑 10 步 |
| 5. 并发锁 + 落库 + 日志 | `get_thread_lock(thread_id)` + `logging` + 落库 Checkpointer | 防连发消息状态写乱；记录每次耗时与异常 |

## 二、高危审批（`interrupt`）是怎么跑通的

```mermaid
flowchart LR
    U[用户: 清空全部记忆] --> M[model 调 forget_all_memories]
    M --> T[tools 执行到 interrupt]
    T -->|暂停并存档| P[返回 __interrupt__ 给前端]
    P -->|用户点 y/n| R["Command(resume=True/False)"]
    R -->|从暂停行恢复| T2[继续执行或取消]
    T2 --> M2[model 总结回复]
```

## 三、完整带注释模板

```python
import logging
import os
import threading
import time
from typing import Annotated

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition
from langgraph.types import Command, interrupt

# 1. 可观测性：用标准 logging 记录每次调用与耗时
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("prod_agent")

MEMORY_DB: dict[str, list[str]] = {
    "alice": ["喜欢喝冰美式", "老家在北京"],
    "bob": ["绝密备忘：不要泄露给别人"],
}


# 2. 状态定义：继承 MessagesState，额外挂载后端注入的身份字段 user_id
class AgentState(MessagesState):
    user_id: str


# 3. 工具与安全：身份注入（防越权） + 高危操作人工确认（interrupt）
@tool
def recall_memory(user_id: Annotated[str, InjectedState("user_id")]) -> str:
    """查询当前登录用户的长期记忆。"""
    notes = MEMORY_DB.get(user_id, [])
    return "；".join(notes) if notes else "暂无记忆"


@tool
def forget_all_memories(user_id: Annotated[str, InjectedState("user_id")]) -> str:
    """清空当前登录用户的全部长期记忆（高危操作，执行前必须人工确认）。"""
    approved = interrupt({
        "action": "forget_all_memories",
        "user_id": user_id,
        "message": f"警告：即将清空用户 {user_id} 的全部记忆，是否确认？(y/n)",
    })
    if not approved:
        return "用户已取消清空操作，记忆保持不变。"

    MEMORY_DB[user_id] = []
    return f"已清空 {user_id} 的全部记忆。"


tools = [recall_memory, forget_all_memories]

# 4. 模型配置：必须设置 timeout 和 max_retries
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    timeout=30.0,
    max_retries=2,
).bind_tools(tools)

SYSTEM_PROMPT = SystemMessage(
    content="你是一个严谨的私人助理。只基于工具返回的结果回答，不要编造用户记忆。"
)


def call_model(state: AgentState) -> dict:
    """模型节点：注入系统提示词 + 裁剪最近消息 + 记录耗时。"""
    recent_messages = state["messages"][-20:]
    prompt_messages = [SYSTEM_PROMPT, *recent_messages]

    t0 = time.perf_counter()
    reply = llm.invoke(prompt_messages)
    cost_ms = (time.perf_counter() - t0) * 1000
    logger.info("model_called user=%s cost_ms=%.1f", state["user_id"], cost_ms)
    return {"messages": [reply]}


# 5. 拼装图 + 持久化 + 并发锁封装
graph = StateGraph(AgentState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")

# 生产上线时把 InMemorySaver() 换成 PostgresSaver / SqliteSaver
app = graph.compile(checkpointer=InMemorySaver())

_THREAD_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def get_thread_lock(thread_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        if thread_id not in _THREAD_LOCKS:
            _THREAD_LOCKS[thread_id] = threading.Lock()
        return _THREAD_LOCKS[thread_id]


def chat_turn(user_id: str, thread_id: str, user_input: str | Command) -> dict:
    """生产级对外入口：后端传 user_id + 按 thread_id 加锁 + recursion_limit 上限。"""
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 10,
    }
    payload = (
        user_input
        if isinstance(user_input, Command)
        else {"messages": [("user", user_input)], "user_id": user_id}
    )

    lock = get_thread_lock(thread_id)
    with lock:
        return app.invoke(payload, config=config)
```

## 四、关键细节逐块拆解（对应第 4、5 段）

1. **模型超时与重试（`timeout=30.0, max_retries=2`）**
   - `timeout=30.0`：调一次大模型超过 30 秒没回就强制报错断开，防止外部接口卡死把整个服务拖挂。
   - `max_retries=2`：遇到网络抖动或临时 429/5xx 错误时自动重试 2 次。
2. **系统提示词（`SYSTEM_PROMPT = SystemMessage(...)`）**
   - 专门用来装"人设和铁律"的消息对象，每次调用模型都放在列表第 1 位，保证模型不跑偏。
3. **防爆 Token（`state["messages"][-20:]` + `*recent_messages`）**
   - `[-20:]`：列表切片，只取最近 20 条发给模型（存档里的完整记录不会丢）。
   - `*recent_messages`：星号解包，把列表里的消息摊开接在 `SYSTEM_PROMPT` 后面。
4. **工具异常兜底（`ToolNode(tools, handle_tool_errors=True)`）**
   - 工具内部报错时自动把错误信息包装成工具消息喂回模型，不会让整条请求直接崩溃。
5. **并发用户锁（`get_thread_lock` + `with lock:`）**
   - `_THREAD_LOCKS` 存每个 `thread_id` 专属的锁；`_LOCKS_GUARD` 是防止两个请求同时新建同一把锁的总门卫。
   - `with lock:` 保证同一个用户排队执行、不同用户互不阻塞。
6. **`chat_turn` 里的三元表达式与 `Command`**
   - 普通对话传字符串 → 包成 `{"messages": [("user", ...)], "user_id": ...}`；
   - `interrupt()` 暂停后传 `Command(resume=True/False)` → 原样传给 `app.invoke`，让图从刚才暂停的那一行继续往下跑。

---
返回：[[索引]] · [[00 总览：LangGraph 三步核心骨架]]
