---
tags:
  - 开发名词
aliases:
  - call 对象
  - ToolCall
created: 2026-11-17
---

# call

> 一句话：`call` 不是 Python 关键字；在 Agent 代码里，它通常是 `for call in msg.tool_calls:` 里的循环变量名，装着模型返回的一张“工具调用工单”对象（含 `.id`、`.function.name`、`.function.arguments`）。

## 是什么

“call”在读 AI 代码时有两种常见意思：
1. **工具调用工单对象（变量名 `call`）**：在 OpenAI SDK 和你的 `AgentStudy` 代码里，模型返回的 `msg.tool_calls` 是一个列表，里面每一项是一次具体的工具请求对象。开发者习惯把遍历它的变量起名叫 `call`（也可以叫 `tc` 或 `item`，换个名字代码照样跑）。
2. **动作 / 魔法方法（“调用”）**：指函数名后面加括号 `fn()` 去执行它（见 [[调用与传递（带括号和不带括号）]]），或者类里写的 `__call__` 方法。

这里优先讲你在 [[工具调用]] 代码里最常看到的 **第 1 种（`call` 工单对象）**。

- **生活类比**：`msg.tool_calls` 是一叠**外卖订单列表**，而 `for call in msg.tool_calls:` 里的 `call` 就是你手里正在处理的那**一张订单**——上面印着订单号（`call.id`）、菜名（`call.function.name`）和备注要求（`call.function.arguments`）。
- **哪里不像**：纸质订单是平面的字；而 `call` 是一个嵌套的 Python 对象（见 [[class：模具]]），用点号一层层往下取属性（`call.function.name`）。

## 用来干什么

- **一次拆多单**：模型一轮可能同时要查北京和上海的天气，`msg.tool_calls` 里就会有 2 个 `call` 对象，靠 `for call in msg.tool_calls:` 逐个执行。
- **拿到执行所需的全部信息**：从 `call` 上取出函数名和参数去本地跑函数，同时把 `call.id` 留着，作为回传 `role: "tool"` 时的对账凭证。
- **对比字典写法**：如果不用 SDK 对象，直接拿原始 [[JSON]] 字典，就得写成 `call["function"]["name"]`；用了 OpenAI SDK 封装好的对象，就能用点号 `call.function.name` 来读，编辑器还能做类型提示。

## 怎么写（在代码里长什么样）

`call` 不是你亲手“写出来”的，而是调完模型 API 后**收到的**。它在结构上长这样（两层点号）：

```text
call
├── .id                  → "call_abc123"          # 这次调用的唯一工单号
├── .type                → "function"             # 固定类型
└── .function            → Function 对象
    ├── .name            → "get_weather"          # 要调用的函数名（str）
    └── .arguments       → '{"city": "Dubai"}'    # 参数（JSON 字符串，注意不是 dict！）
```

**读 AI 代码时最容易踩的坑**：
- **误以为 `call` 是 Python 关键字**：看到 `for call in msg.tool_calls:` 或 `def handle(call):` 别慌，它只是个普通变量名，换成 `for tool_call in msg.tool_calls:` 效果一模一样。
- **区分 `call.function` 和 `toolbox.call()`**：在你的 `agent_loop.py` 里，既有变量 `call`（名词：工单对象），也有 `toolbox.call(...)`（动词：Toolbox 类的一个方法，意思是“去执行某工具”），看它**后面有没有跟括号**就能分清。
- **漏写中间的 `.function`**：新手常直接写 `call.name` 或 `call.arguments`，会报 `AttributeError`，中间必须多一层 `.function`。

## 小例子

下面模拟模型一次返回两张工单（同时查两个城市），以及代码如何遍历 `call` 对象：

```python
import json
from types import SimpleNamespace

# 模拟模型返回的两条 call 对象（真实项目里由 OpenAI SDK 自动生成）
tool_calls = [
    SimpleNamespace(
        id="call_01",
        function=SimpleNamespace(name="get_weather", arguments='{"city": "Dubai"}'),
    ),
    SimpleNamespace(
        id="call_02",
        function=SimpleNamespace(name="get_weather", arguments='{"city": "Beijing"}'),
    ),
]

for call in tool_calls:
    fn_name = call.function.name                    # 取出函数名
    args = json.loads(call.function.arguments)      # 把 JSON 字符串解析成字典
    print(f"工单 {call.id}: 准备执行 {fn_name}({args['city']})")
```

## 逐行讲解

- `第 2 行` `from types import SimpleNamespace` —— Python 内置小工具，能临时造一个支持点号取值（`x.a`）的对象，用来在本地模拟 SDK 返回的数据。
- `第 5–14 行` `tool_calls = [...]` —— 模拟 `msg.tool_calls` 列表：里面放了两个工单对象，各自有 `.id` 和嵌套的 `.function`。
- `第 16 行` `for call in tool_calls:` —— 挨个取出列表里的每一张工单，放到叫 `call` 的变量里。
- `第 17 行` `fn_name = call.function.name` —— 用点号两层取值，拿到 `"get_weather"`。
- `第 18 行` `args = json.loads(call.function.arguments)` —— 先通过 `.function.arguments` 拿到字符串 `'{"city": "Dubai"}'`，再用 `json.loads` 转成字典 `{"city": "Dubai"}`。
- `第 19 行` `print(...)` —— 把 `call.id`、函数名和解析后的城市打印出来；在真实的 `agent_loop.py` 里，这里就是把 `call.id` 塞进 `tool_call_id` 回传给模型。

## 小测验

读下面这几行模仿 `agent_loop.py` 写的代码，里面有 **2 处错误**（一处是属性层级写错了，一处把“工单变量”和“JSON 解析”混在一起了），请找出来并说明怎么改：

```python
for call in msg.tool_calls:
    args = json.loads(call.arguments)
    res = toolbox.call(call.name, **args)
    history.append({"role": "tool", "tool_call_id": call.id, "content": res})
```

> [!success]- 答案（先自己想，再点开）
> 1. **两处都漏了 `.function` 层级**：`call.arguments` 应改为 `call.function.arguments`，`call.name` 应改为 `call.function.name`。工单对象里，函数名和参数都挂在 `.function` 下面，直接 `call.name` 会报 `AttributeError`。
> 2. **额外提醒**：`toolbox.call(...)` 里的 `.call` 是方法调用，而括号里的 `call.function.name` 里的 `call` 是循环变量名——如果觉得名字太像容易看晕，把循环写成 `for tc in msg.tool_calls:` 会更清晰。

## 我的作答

- 2026-11-19 UTC+4：「`call` 不能直接接 `name` 或 `arguments`，需要用 `call.function.` 来调用」 → **对（2/2 找齐）**。两处都漏了 `.function` 层级，应分别为 `call.function.arguments` 和 `call.function.name`。

## 相关

- 前置知识：[[工具调用]]、[[点号（.）]]、[[JSON]]、[[class：模具]]
- 接着学：[[JSON Schema]]、[[拆解 Toolbox 类]]
- 在 Agent 代码中出现：[[01 第一个 Agent]]、[[10 v9 代码讲解]]（`agent_loop.py`）

---
返回：[[开发名词索引]] · [[索引]]
