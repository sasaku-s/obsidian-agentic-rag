---
tags:
  - 开发名词
aliases:
  - JsonSchema
  - 参数说明书
created: 2026-11-19
---

# JSON Schema

> 一句话：用来描述和校验 [[JSON]] 数据“必须长什么样”的说明书（它本身也是一段 JSON），在 Agent 里就是发给模型的工具参数模板。

## 是什么

[[JSON]] 规定的是数据长什么样（比如 `{"city": "Dubai"}`），而 **JSON Schema** 规定的是“**这份 JSON 必须有哪些字段、每个字段是什么类型、哪些必填、哪些只能从几个选项里挑**”。

- **生活类比**：它就像报销单或快递单的**空白表格模板**——模板上标明了“姓名（必填、文字）”“金额（数字）”“是否加急（是/否）”；你填好交上去的那张单子才是具体的 JSON 数据。
- **哪里不像**：纸质表格靠人眼核对，填错了也能交上去；JSON Schema 是给程序和大模型看的，程序可以拿着它**自动校验**，格式不对直接拒收，大模型也靠它知道调工具时该填哪些栏。

## 用来干什么

1. **给模型发“工具说明书”（[[工具调用]]）**：无论是原生 OpenAI/Anthropic 的 `tools` 参数，还是 LangChain 的 `@tool` 自动转换，发给大模型的工具参数定义全都是 JSON Schema。
2. **约束模型“结构化输出”（Structured Outputs）**：需要模型返回固定格式（比如抽取简历里的姓名、技能列表、工作年限）时，把 JSON Schema 传给 API，强制模型只能按模板吐 JSON。
3. **API 接口与配置文件校验**：比如 [[FastAPI]] 配合 [[Pydantic]]，会自动把 Python 类型转成 JSON Schema，在请求进入函数前就把缺字段、类型错的脏数据拦下来。
4. **替代方案与取舍**：不用它的话，只能在提示词里用自然语言写“请返回包含 city 的 JSON”，或者自己手写一堆 `if not isinstance(...)` 检查。前者模型经常多写废话或改字段名，后者既啰嗦又容易漏。

## 怎么写

一个标准的工具参数 Schema 通常包含下面几个核心关键字：

| 关键字 | 作用 | 常见写法 |
|---|---|---|
| `type` | 规定当前数据是什么类型 | `"object"`、`"string"`、`"integer"`、`"number"`、`"boolean"`、`"array"` |
| `properties` | 当 `type` 是 `"object"` 时，列出里面有哪些字段 | `{"city": {"type": "string", "description": "..."}}` |
| `required` | 规定哪些字段**必须填写**（写字段名列表） | `["city"]` |
| `description` | 用自然语言解释这个字段干嘛用（**写给大模型看的**） | `"城市名，如 Beijing"` |
| `enum` | 限定只能从固定的几个值里选，不准自由发挥 | `["high", "medium", "low"]` |
| `additionalProperties` | 是否允许出现 `properties` 之外的多余字段 | `false`（严格模式推荐设为 `false`） |

**新手最容易踩的 3 个坑：**
1. **把 JSON 类型写成 Python 类型**：Schema 里必须写 `"string"`、`"integer"`、`"boolean"`、`"array"`、`"object"`，**不能**写成 `"str"`、`"int"`、`"bool"`、`"list"`、`"dict"`。
2. **`required` 里的名字和 `properties` 对不上**：比如 `properties` 里叫 `user_name`，`required` 里写成 `username`，校验直接报错或模型填错。
3. **把敏感身份字段（如 `user_id`）写进 Schema**：只要出现在 `properties` 里，模型就能看见并尝试填写，用户说“帮我查 Bob 的记录”就可能造成越权。这类字段应当拿掉，改由代码注入（或 LangGraph 的 `InjectedState`）。

## 小例子

下面是一个 Agent“创建日程提醒”工具的参数 JSON Schema，覆盖了对象、字符串、枚举、整数、布尔值、数组和必填约束：

```json
{
  "type": "object",
  "properties": {
    "title": {
      "type": "string",
      "description": "提醒事项的标题"
    },
    "priority": {
      "type": "string",
      "enum": ["low", "medium", "high"],
      "description": "优先级，只能选 low、medium 或 high"
    },
    "advance_minutes": {
      "type": "integer",
      "minimum": 0,
      "description": "提前多少分钟提醒"
    },
    "tags": {
      "type": "array",
      "items": {"type": "string"},
      "description": "分类标签列表，如 ['工作', '施工']"
    },
    "notify_email": {
      "type": "boolean",
      "description": "是否同时发送邮件通知"
    }
  },
  "required": ["title", "priority"],
  "additionalProperties": false
}
```

## 逐行讲解

- `第 2 行` `"type": "object"` —— 说明整份参数是一个 JSON 对象（对应 Python 里的 `dict`），所有工具参数的顶层几乎都是 `"object"`。
- `第 3–7 行` `"title": {"type": "string", "description": ...}` —— 定义文本字段 `title`；`description` 越具体，模型填错的概率越低。
- `第 8–12 行` `"priority"` 与 `"enum": ["low", "medium", "high"]` —— 用 `enum` 把模型的选择锁死在这三个英文值里，防止它有时候填 `"高"`、有时候填 `"urgent"` 导致后端代码判断失败。
- `第 13–17 行` `"advance_minutes"` 与 `"minimum": 0` —— 类型是整数（`integer`，区分于带小数的 `number`），并限制不能填负数。
- `第 18–22 行` `"tags": {"type": "array", "items": {"type": "string"}}` —— 定义数组时，必须用 `items` 说明数组**里面的每一项**是什么类型。
- `第 23–26 行` `"notify_email": {"type": "boolean"}` —— 布尔开关，模型只会填 `true` 或 `false`。
- `第 28 行` `"required": ["title", "priority"]` —— 这两项必填；没列在里面的 `advance_minutes`、`tags`、`notify_email` 都是可选参数，模型没把握时可以不填。
- `第 29 行` `"additionalProperties": false` —— 禁止模型额外编造没定义过的字段，避免 Python 执行 `func(**args)` 时因为多出未知参数而报 `TypeError`。

## 小测验

下面是一段想给“查询用户记忆”工具用的 JSON Schema，里面藏了 **3 处问题**（既有语法/类型错误，也有 Agent 安全隐患），请全部找出来并说明怎么改：

```json
{
  "type": "object",
  "properties": {
    "user_id": {"type": "string", "description": "要查询的用户 ID"},
    "query": {"type": "str", "description": "搜索关键词"},
    "top_k": {"type": "integer", "description": "最多返回几条"}
  },
  "required": ["keyword"]
}
```

> [!success]- 答案（先自己想，再点开）
> 1. **写了 Python 类型名 `"str"`**：第 5 行 `"type": "str"` 应改为 `"string"`（JSON Schema 不认识 `"str"`）。
> 2. **`required` 字段名对不上**：第 8 行 `"required": ["keyword"]` 里的 `"keyword"` 在 `properties` 中根本不存在，应改为 `["query"]`（与第 5 行的键名一致）。
> 3. **安全隐患（越权风险）**：第 4 行把 `"user_id"` 放进了 `properties`，模型能看到并填写它，用户只要说“查一下 bob 的记忆”就可能越权；应从 Schema 中删掉 `user_id`，改由后端代码从当前登录身份注入（或在 LangGraph 中用 `InjectedState`）。

## 我的作答

- 2026-11-19 UTC+4：「首先，不应该把 `user_id` 写进 `properties` 里。其次，Schema 是 json 格式，不可以使用 `str`；最后 `required` 里，`keyword` 不包含在上面，应该是 `query`」 → **对（3/3 找齐）**。准确找出了越权安全隐患、JSON 类型误写为 Python `str`（应为 `"string"`）、以及 `required` 与 `properties` 键名不一致三处问题。

## 相关

- 前置知识：[[JSON]]、[[工具调用]]、[[call]]、[[字典 dict]]
- 接着学：[[Pydantic]]、[[序列化]]、[[MCP]]
- 在 Agent 代码中出现：[[01 第一个 Agent]]、[[05 天气与待办]]、[[03 自定义 State 与防越权注入]]

---
返回：[[开发名词索引]] · [[索引]]
