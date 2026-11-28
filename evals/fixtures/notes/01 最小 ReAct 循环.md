---
tags:
  - LangGraph
  - LangChain
  - Agent
  - 实战笔记
created: 2026-11-18
---

# 01 最小 ReAct 循环（查天气 + 算加法）

> 对应代码：`D:\AntigravityWorkSpace\AgentStudy\langgraph_practice\01_react_agent.py`
> 前置概念：[[LangChain 与 LangGraph]]、[[工具调用]]、[[call]]

## 一、核心图结构

把原生手写 Agent 里的 `for` 循环，画成一张带状态的图：

```mermaid
flowchart LR
    S((START)) --> M[model: 思考并决定是否调工具]
    M -->|有 tool_calls| T[tools: ToolNode 执行工具]
    T -->|回传 ToolMessage| M
    M -->|无 tool_calls| E((END))
```

## 二、为什么这么写（对照原生手写版）

| LangGraph 写法 | 作用 | 对应原生手写版 |
|---|---|---|
| `@tool` + docstring | 自动读取类型注解和文档字符串，生成工具 JSON Schema | 手写 `TOOLS` 字典与 JSON Schema |
| `tools = [get_weather, add]` | 统一工具清单，保证"发给模型看的"和"实际执行的"一致 | `Toolbox` 注册表 |
| `llm_with_tools = llm.bind_tools(tools)` | 绑定工具说明书，**必须赋值给新变量**（不原地修改 `llm`） | 请求模型时传入 `tools=...` |
| `StateGraph(MessagesState)` | 建一张带公共状态板的图，默认维护 `messages` 列表 | `messages = [...]` |
| `return {"messages": [reply]}` | 只返回**这一步新增的消息**，`MessagesState` 会自动追加（reducer） | `messages.append(reply)` |
| `ToolNode(tools)` | 预制节点：读 `tool_calls` → 解析参数 → 执行函数 → 包成 `role="tool"` + `tool_call_id` 塞回状态 | `for call in msg.tool_calls` + `json.loads` + 回传 `ToolMessage` |
| `add_edge(START, "model")` | 入口边：用户提问后先进入模型节点 | 循环第 1 步先问模型 |
| `add_conditional_edges("model", tools_condition)` | 条件边：检查最后一条消息是否有 `tool_calls`，有去 `"tools"`，没有去 `END` | `if not msg.tool_calls: break` |
| `add_edge("tools", "model")` | 普通边（闭环）：工具跑完无条件回到模型，继续思考或总结 | 循环体末尾回到下一轮 |
| `app = graph.compile()` | 检查图结构是否合法（有没有断头路/拼错的节点名），编译为可运行对象 | — |

### 建图固定 4 步速查（防空手写卡壳）

记清每一句括号里**"传字符串还是传函数（不加括号）"**：

```python
# 1. 建空白图纸（MessagesState 是复数）
graph = StateGraph(MessagesState)

# 2. 放站点：第 1 个参数是"字符串名字"，第 2 个参数是函数名或 ToolNode(tools)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools))

# 3. 连线（START / END 是常量，不加引号；如果改了站点名，这里的字符串要同步改）
graph.add_edge(START, "model")                       # 普通边：起点 -> model
graph.add_conditional_edges("model", tools_condition) # 条件边：model -> tools 或 END
graph.add_edge("tools", "model")                     # 普通边：tools -> model（闭环）

# 4. 编译 + 运行
app = graph.compile()
result = app.invoke({"messages": [("user", "你的问题")]})
```

## 三、完整带注释代码

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition


# 1. 定义工具
# 为什么这么写：模型看不到 Python 函数体，只能看懂 JSON Schema（工具说明书）。
# @tool 装饰器会自动做两件事：
#   1) 读参数名和类型注解（如 a: int, b: int），生成参数格式要求；
#   2) 读三引号 docstring（如 """计算两个整数的和"""），作为“什么时候该用这个工具”的说明。
@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    fake_data = {"北京": "晴，12°C", "上海": "多云，18°C", "迪拜": "晴，30°C"}
    return fake_data.get(city, f"{city}：暂无数据")


@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和"""
    result = a + b
    return result


# 为什么单独放一个 tools 列表：
# 后面“告诉模型有哪些工具”(bind_tools) 和 “真正执行工具”(ToolNode) 共用这同一份清单，
# 防止两边不一致（比如告诉模型有工具 A，执行时却找不到 A）。
tools = [get_weather, add]


# 2. 初始化模型，并把工具说明书绑上去
# 为什么用 ChatOpenAI：DeepSeek 兼容 OpenAI 协议，换 base_url 和 api_key 就能直接用。
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com",
    api_key=os.environ["DEEPSEEK_API_KEY"],
)
# 为什么一定要赋值给新变量 llm_with_tools：
# bind_tools() 不会原地修改 llm，而是返回一个“绑定了工具说明书的新模型对象”。
# 如果只写 llm.bind_tools(tools) 不赋值，模型调用时还是看不到工具。
llm_with_tools = llm.bind_tools(tools)


# 3. 定义节点函数（图里的一个“站点”）
# 为什么只返回 {"messages": [reply]}，而不是自己拼接 state["messages"] + [reply]：
# MessagesState 给 messages 字段配了“追加规则”(reducer)。
# 节点只负责返回“这一步新增的消息”，框架会自动把它追加到历史消息末尾。
# （如果自己拼完整列表再返回，消息会重复翻倍！）
def call_model(state: MessagesState) -> dict:
    """模型节点：把历史消息发给模型，返回模型的新回复。"""
    reply = llm_with_tools.invoke(state["messages"])
    return {"messages": [reply]}


# 4. 拼装状态图：START -> model -> (tools <-> model) -> END
# 为什么用 StateGraph(MessagesState)：
# 整个图在节点之间传递的“公共状态板”就是一个字典，里面默认带着 messages 列表。
graph = StateGraph(MessagesState)

# 注册两个站点：
# - "model"：负责思考，决定直接回答还是下发工具工单（tool_calls）
# - "tools"：LangGraph 预制节点 ToolNode，自动读取最后一条消息里的 tool_calls、
#            json.loads 参数、调用对应函数，并把结果包成 ToolMessage（role="tool" + tool_call_id）塞回状态
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools))

# 起点连到 model：用户一提问，先让模型看一眼
graph.add_edge(START, "model")

# 条件边（岔路口）：相当于手写循环里的 `if not msg.tool_calls: break`
# tools_condition 会自动检查最后一条消息里有没有 tool_calls：
#   - 有 -> 跳去 "tools" 节点执行
#   - 没有 -> 跳去 END 结束整张图
graph.add_conditional_edges("model", tools_condition)

# 普通边（闭环）：工具执行完后，必须无条件回到 "model"，
# 让模型看着工具返回的结果，决定是“继续调下一个工具”还是“总结答案回复用户”。
graph.add_edge("tools", "model")

# 为什么必须 compile()：
# 检查图有没有断头路/拼写错误（比如节点名写错成 "tool" 就会在这里暴露），
# 并把图纸编译成可以 .invoke() 的可执行程序。
app = graph.compile()


if __name__ == "__main__":
    question = "北京天气怎么样？顺便帮我算一下 17 + 25 等于多少？"
    # 输入也是增量的：把用户这一句话作为第一条消息塞进 state["messages"]
    result = app.invoke({"messages": [("user", question)]})

    # 打印每一步的消息流，方便看清内部过程：
    # [human] 用户问题 -> [ai] 下发 tool_calls -> [tool] 工具结果 -> [ai] 最终回答
    for msg in result["messages"]:
        print(f"[{msg.type}] {msg.content or msg.tool_calls}")
```

## 四、实际运行消息流

提问：`"北京天气怎么样？顺便帮我算一下 17 + 25 等于多少？"`

1. `[human]` 用户提问。
2. `[ai]` 模型一次性发出 2 个 `tool_call`：`get_weather(city='北京')` 和 `add(a=17, b=25)`。
3. `[tool]` `晴，12°C`（`ToolNode` 自动执行第 1 个工单）。
4. `[tool]` `42`（`ToolNode` 自动执行第 2 个工单）。
5. `[ai]` 综合两个结果给出最终回答。

## 五、本次踩坑记录

1. **`@tool` 函数必须写 docstring**：漏写会直接报错 `ValueError: Function must have a docstring if description not provided.`，因为模型靠它理解工具用途。
2. **节点名要严格一致**：`add_node("tools", ...)` 叫 `"tools"`，写边时写成 `"tool"` 少一个 `s` 会对不上。

---
返回：[[索引]] · [[LangChain 与 LangGraph]]
