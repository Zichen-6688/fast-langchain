# fast-langchain

用 Rust 实现核心逻辑、保持 LangChain 原有 Python API 调用方式的兼容库。目标是在不改变用户代码写法的前提下，提升运行速度并降低 CPU 与内存占用。

迁移只需一行：

```python
import fast_langchain as langchain

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    ("human", "{question}"),
])
value = prompt.invoke({"question": "Hi"})
print(value.to_messages())
```

也可以直接导入子包：

```python
from fast_langchain.prompts import PromptTemplate
from fast_langchain.runnables import RunnableLambda
from fast_langchain.schema import Document
```

## 当前覆盖范围

核心原语由 Rust 扩展模块 `_fast_langchain` 实现，Python 层 `fast_langchain/` 提供薄封装与重导出：

| 模块 | 主要内容 |
| --- | --- |
| `messages` | `BaseMessage`、`HumanMessage`、`AIMessage`、`SystemMessage`、`ToolMessage`、`FunctionMessage`、`ChatMessage` 及各 `*Chunk` 类型、工具调用、内容块、过滤/裁剪、近似 token 计数、序列化 |
| `documents` | `Document`、`BaseMedia`、`Blob`、`DocumentTransformer` 相关能力、序列化与复制 |
| `prompt_values` | `PromptValue`、`StringPromptValue`、`ChatPromptValue` |
| `prompts` | `PromptTemplate`（f-string、mustache、partial、模板校验）、`ChatPromptTemplate`、`MessagesPlaceholder`、消息格式化与 `+` 组合 |
| `runnables` | `RunnableLambda`、`RunnableSequence`、`RunnableParallel`、`RunnablePassthrough`、`RunnableAssign`、`RunnablePick`、`RunnableBranch`、`RunnableWithFallbacks`、`RunnableRetry`、`RunnableBinding`、`RunnableConfig`、批处理、流式与异步接口 |
| `output_parsers` | `StrOutputParser`、`JsonOutputParser`、`PydanticOutputParser`、`CommaSeparatedListOutputParser`、`JsonOutputFunctionsParser` 等 |
| `text_splitters` | `CharacterTextSplitter`、`RecursiveCharacterTextSplitter`、`MarkdownHeaderTextSplitter`、`RecursiveJsonSplitter`、`TokenTextSplitter` 及按语言切分 |
| `vectorstores` | `InMemoryVectorStore`（向量相似度检索、过滤、MMR、持久化、`as_retriever`）与 `VectorStoreRetriever` |
| `globals` | `set_debug` / `get_debug` / `set_verbose` / `get_verbose` 等兼容入口 |
| `exceptions` | `LangChainException`、`OutputParserException`、`ContextOverflowError` 等异常类型 |

`schema/` 子包提供与原库一致的兼容导入路径，例如 `fast_langchain.schema.messages`。

尚未覆盖完整 LangChain 的高层 Chain、Agent、LLM/ChatModel 供应商集成及回调体系；这些模块仍可通过 `langchain/` 原库使用。后续可按相同模式继续把热点模块下沉到 Rust。

## 目录结构

```text
fast-langchain/
├── Cargo.toml               # Rust crate 配置（PyO3 扩展）
├── pyproject.toml           # maturin 构建配置
├── src/                     # Rust 实现
│   ├── lib.rs               # 模块注册
│   ├── messages.rs
│   ├── documents.rs
│   ├── prompt_values.rs
│   ├── prompts.rs
│   ├── runnables.rs
│   ├── output_parsers.rs
│   ├── text_splitters.rs
│   ├── vectorstores.rs
│   ├── globals.rs
│   └── exceptions.rs
├── python/fast_langchain/   # Python 薄壳（重导出与少量兼容辅助）
│   └── schema/              # 兼容导入路径
└── tests/                   # pytest 用例
```

## 安装与构建

需要 Rust 工具链和 Python 3.9+。

开发安装（在 `fast-langchain/` 目录下）：

```bash
python -m venv .venv
.venv/Scripts/python -m pip install maturin pytest pydantic   # Windows
# Linux/macOS: .venv/bin/python -m pip install maturin pytest pydantic
.venv/Scripts/python -m maturin develop --release
```

构建 wheel：

```bash
.venv/Scripts/python -m maturin build --release -o dist
```

运行测试：

```bash
.venv/Scripts/python -m pytest -q tests
```

## 说明

- Rust 扩展负责消息/文档操作、提示模板渲染、Runnable 组合执行、输出解析、文本切分和内存向量检索；Python 层只做名称重导出、枚举与兼容辅助，因此迁移成本低。
- 性能收益取决于工作负载：对大量消息操作、模板渲染、切分与批量 Runnable 执行更明显；单个包含 Python 回调（如自定义函数、embedding 实现）的调用仍会跨越 Python 边界。
