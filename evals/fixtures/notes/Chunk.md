---
tags:
  - 开发名词
aliases:
  - 切块
  - 分块
  - Chunking
created: 2026-11-11
---

# Chunk

> 一句话：Chunk（块）是把长文档切成的小段；RAG 按块存、按块检索，所以块切得好不好，直接决定能不能找到对的资料。

## 是什么
- 直觉：把一本厚书拆成一张张"知识卡片"，每张卡片只讲一件事，单独拿出来也看得懂。
- 准确说法：切块（chunking）是 [[RAG]] 流水线的第一步，把文档拆成大小适中的文本片段，每段配上元数据（metadata，来源、章节等），之后再转成 [[Embedding]] 存进 [[向量数据库]]。
- 不像的地方：卡片是人按意思写的；程序切块常常是机械的，可能一刀切在句子中间，所以需要"按结构切 + 重叠 + 补标题"这些技巧来弥补。

## 用来干什么
1. **RAG 知识库**：手册、笔记、网页切块后建索引，提问时只取最相关的几块。
2. **长期记忆**：把历史对话按话题切块存起来，需要时只召回相关的几条（见 [[02 记忆]]）。
3. **长文档处理**：文档超出上下文时，分块总结再合并（见 [[09 上下文压缩]]）。
- 替代方案：不切块，整篇塞进 [[Prompt]]——资料少时最简单，资料多了贵、慢、放不下；或者整篇做一个向量——主题太杂，检索不准。

## 怎么写
| 技巧 | 做法 | 为什么 |
|---|---|---|
| 按结构切 | 先按标题、段落、代码块、表格切，字数只作上限保护 | 保证每块意思完整 |
| 大小适中 | 常见起点 200–800 token，用 [[12 评测集]] 调 | 太小丢上下文，太大主题混杂 |
| 重叠（overlap） | 相邻块重复 10%–20% | 防止关键句被切口切断 |
| 元数据 | 记 `source`、`section`、位置 | 可标出处、可过滤 |
| 补标题 | 把章节标题拼到块开头 | "它默认 30 秒"变成"超时设置：它默认 30 秒" |

**新手坑：**
- **按字数硬切**：`text[i:i+500]` 会切断句子甚至单词，"**不要**在生产环境执行"可能被切成两半，意思反转。
- **没有 overlap**：切口附近的信息检索不到。
- **丢掉元数据**：之后没法标注出处，也没法按章节过滤。
- **`chunk_size` 单位搞混**：是字符还是 token？中文一个字约等于一个以上 token，差别很大。
- **把表格、代码拦腰切断**：表格每块要带表头，代码按函数切。

## 小例子
```python
def chunk_markdown(text: str, source: str, max_chars: int = 300, overlap: int = 50) -> list[dict]:
    chunks = []
    for section in text.split("\n## "):
        lines = section.strip().split("\n")
        if not lines[0]:
            continue
        title = lines[0].lstrip("# ")
        body = "\n".join(lines[1:]).strip()
        start = 0
        while start < len(body):
            piece = body[start:start + max_chars]
            chunks.append({
                "text": f"{title}：{piece}",
                "source": source,
                "section": title,
                "start": start,
            })
            if start + max_chars >= len(body):
                break
            start += max_chars - overlap
    return chunks

doc = "## 部署\n先安装 Docker，再运行 docker compose up。\n## 超时设置\n默认是 30 秒，可在 config.yaml 里修改。"
for c in chunk_markdown(doc, "manual.md", max_chars=20, overlap=5):
    print(c["section"], c["start"], "|", c["text"])
```
输出（已实际运行验证）：
```text
部署 0 | 部署：先安装 Docker，再运行 docke
部署 15 | 部署：docker compose up。
超时设置 0 | 超时设置：默认是 30 秒，可在 config.y
超时设置 15 | 超时设置：fig.yaml 里修改。
```

## 逐行讲解
- **第 1 行** `def chunk_markdown(..., max_chars=300, overlap=50) -> list[dict]` —— 块大小和重叠做成参数并给默认值（见 [[参数默认值]]），方便以后调参。返回"字典列表"，每个字典是一块。注意单位是**字符**不是 token。
- **第 3 行** `for section in text.split("\n## ")` —— **第一层：按结构切**。以二级标题为界，保证不同章节不会混进同一块。
- **第 4–6 行** `lines = ...` / `if not lines[0]: continue` —— 去掉首尾空白后按行拆；空段直接跳过，避免产生空块。
- **第 7–8 行** `title = lines[0].lstrip("# ")` / `body = ...` —— 第一行是标题（第一节前面还带着 `## `，用 `lstrip` 去掉），其余是正文。
- **第 9–11 行** `while start < len(body)` + `body[start:start + max_chars]` —— **第二层：字数上限保护**。章节太长时才继续切，用 [[切片]] 取一段。这里是按字符硬切，所以输出里出现了 `docke`、`config.y` 这种被切断的词；更好的做法是先按句号、换行切，再合并到上限以内。
- **第 12–17 行** `chunks.append({...})` —— 每块带四个字段：
  - `"text": f"{title}：{piece}"`：**补标题**，让每块单独看也知道在讲什么；
  - `"source"`、`"section"`、`"start"`：**元数据**，用于标注出处、按章节过滤、定位原文。
- **第 18–19 行** `if start + max_chars >= len(body): break` —— 已经切到末尾就停，否则会多出一个只有重叠部分的重复块。
- **第 20 行** `start += max_chars - overlap` —— 下一块的起点**往回退 overlap 个字**，这就是重叠。输出里 `docke` 和 `fig.y` 在相邻两块中各出现一次，就是它的效果。注意 `overlap` 必须小于 `max_chars`，否则 `start` 不前进，会死循环。
- **第 23–25 行** 测试数据与打印 —— 故意把 `max_chars` 调到 20，才能看到切块和重叠的效果；真实项目里会大得多。

## 补充：谁来切、效果受什么影响
**谁来切**：绝大多数由程序自动切（资料多、常更新）。人参与的情况有四种：
- 高价值小资料（FAQ、规则）人工整理成一问一答一块，效果往往最好；
- 人定规则、程序执行（最常见）；
- 让 LLM 按语义切或给每块写摘要，效果好但慢、贵；
- 切完人工抽查几十块，便宜但常被省掉。

**效果受什么影响**（从大到小）：
1. **原始文档的质量和格式**：PDF 解析常出现页眉页脚混入、双栏串行、表格乱序；扫描件有 OCR 错字。原文乱了，怎么切都没用，所以先打印几块看看。
2. **切法是否贴合结构**：手册按章节，代码按函数，对话按话题，表格按行并带表头。
3. **块大小和问题类型匹配**：细节问题适合小块，概括问题适合大块，否则答案分散、top_k 取不全。
4. **每块是否自带上下文**：补标题、补文档名、元数据完整。
5. **下游配合**：Embedding 模型有长度上限、要选中文表现好的；块小时 top_k 要调大；块大小 × top_k = 每次塞进 prompt 的量。

**怎么判断好坏**：用 [[12 评测集]]，准备二三十个真实问题并标好答案所在的块，换不同切法比较正确块是否被检索出来（召回率）。AI 生成的 RAG 代码如果只有切块函数、没有任何抽查或评测，就要打问号。

## 补充：字符 vs token
- Python 的 `len()` 数的是字符，不分中英文，一个汉字、一个字母都算 1。
- 同样 500 字符换算成 token 差很多：英文约 3–4 字母一个 token（约 120–170 token），中文约 1–2 字一个 token（约 250–500 token），随模型不同。
- 按 token 设上限：把数长度的方式从 `len()` 换成分词器（tokenizer）：

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    return len(enc.encode(text))
```

- 代码里看到 `from_tiktoken_encoder`、`TokenTextSplitter`、`length_function=count_tokens`，说明按 token 算；只有 `chunk_size=500` 通常是按字符算。
- 要对齐的是 **Embedding 模型**的上限，最好用它自带的 tokenizer；不想引入分词器时，就按字符估算并留余量（如上限 512 token、中文为主，`max_chars` 设 300 左右）。

## 小测验
下面是一段 AI 生成的切块代码，用于给产品手册建 RAG 索引。它有哪些问题？（至少说出两个）

```python
def chunk(text):
    return [text[i:i+500] for i in range(0, len(text), 500)]
```

> [!success]- 答案（先自己想，再点开）
> 1. **按字数硬切**：不看标题、段落和句子，会把句子、表格、代码拦腰切断，甚至让"不要……"这类否定句意思反转。
> 2. **没有 overlap**：步长等于块大小，切口附近的信息检索不到。
> 3. **没有元数据**：只返回字符串列表，丢了来源和章节，之后没法标出处、没法过滤。
> 4. **单位不明**：500 是字符，不是 token，中文时实际 token 数会更多，可能超出预期。
> 5. 加分项：没有补标题，单独一块可能不知道在讲哪个功能。

## 我的作答
- 2026-11-11：「① 强硬截断，容易断章取义；② 没有 overlap，切口附近信息丢失；③ 没有标题、元数据」 → 对；答出了三个最关键的问题。可补充：500 的单位是字符不是 token，中文可能超出 Embedding 模型的长度上限而被截断。

## 相关
- 前置知识：[[RAG]]、[[切片]]、[[字典 dict]]、[[while：条件成立就一直做]]
- 接着学：[[Embedding]]、[[向量数据库]]
- 在 Agent 代码中出现：[[02 记忆]]、[[09 上下文压缩]]、[[12 评测集]]

---
返回：[[开发名词索引]] · [[索引]]
