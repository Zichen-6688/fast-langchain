# fast-langchain

GitHub 开源仓库：<https://github.com/Zichen-6688/fast-langchain>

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

## 性能基准

![运行速度对比](https://raw.githubusercontent.com/Zichen-6688/fast-langchain/main/docs/benchmark_speedup.png)

![峰值内存占用对比](https://raw.githubusercontent.com/Zichen-6688/fast-langchain/main/docs/benchmark_memory.png)

测试环境：Windows、Python 3.12、`fast_langchain 0.1.0`（release 构建）、`langchain-core 1.9.5`、`langchain-text-splitters 1.2.0`，已安装 `numpy`。每个（实现，工作负载）组合在独立子进程中执行，预热后正式运行 4 次取中位数；两种实现运行同一套业务代码（仅调整导入），输出摘要校验一致。

| 工作负载 | langchain 耗时 | fast 耗时 | 提速 | langchain CPU | fast CPU | langchain 峰值 RSS | fast 峰值 RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 消息创建 4 万条 | 0.2052s | 0.0523s | **3.92x** | 0.203s | 0.047s | 69.7 MB | 22.1 MB |
| `message_to_dict` 2 万次 | 0.0251s | 0.0140s | **1.79x** | 0.023s | 0.016s | 69.8 MB | 22.2 MB |
| `PromptTemplate.format` 3 万次 | 0.1162s | 0.0755s | **1.54x** | 0.117s | 0.078s | 71.4 MB | 22.2 MB |
| `ChatPromptTemplate.invoke` 1.5 万次 | 1.6076s | 0.1110s | **14.48x** | 1.594s | 0.109s | 73.0 MB | 22.6 MB |
| `PromptTemplate \| Lambda \| StrOutputParser` 2 万次 | 6.0417s | 0.0721s | **83.83x** | 5.953s | 0.070s | 72.4 MB | 23.7 MB |
| `RunnableParallel.batch` 6000 项 × 3 分支 | 5.2281s | 0.0170s | **306.81x** | 6.258s | 0.016s | 91.1 MB | 27.7 MB |
| `JsonOutputParser.parse` 3 万次 | 0.1602s | 0.0419s | **3.82x** | 0.156s | 0.047s | 70.3 MB | 22.1 MB |
| `PydanticOutputParser.parse` 8000 次 | 0.0526s | 0.0185s | **2.84x** | 0.047s | 0.016s | 70.1 MB | 31.8 MB |
| `RecursiveCharacterTextSplitter` 25 次 | 0.1371s | 0.0672s | **2.04x** | 0.141s | 0.063s | 70.5 MB | 23.4 MB |
| `InMemoryVectorStore.add_texts` 1200 条 | 0.0174s | 0.0176s | **0.99x** | 0.016s | 0.016s | 74.8 MB | 26.9 MB |
| `InMemoryVectorStore.similarity_search` 120 次 k=5 | 0.3636s | 0.0116s | **31.26x** | 0.367s | 0.016s | 75.4 MB | 26.1 MB |

- 导入并完成初始化的基线 RSS 中位数：langchain 约 **70.1 MB**，fast_langchain 约 **22.2 MB**，降低约 **68%**。
- 计算和调度密集型路径提速显著：Runnable 链与并行批处理约 84x–307x，聊天提示模板约 14x，向量检索约 31x，消息与解析类约 1.5x–4x。
- `vector_add` 基本持平，因为嵌入向量由测试中的 Python `FakeEmbeddings` 生成，耗时主要花在 Python 回调上。

复现：

```bash
.venv/Scripts/python -m pip install langchain-core langchain-text-splitters numpy psutil
.venv/Scripts/python benchmarks/bench.py --all --trials 4
.venv/Scripts/python benchmarks/plot.py   # 重新生成 docs 下的两张基准图
```

基准脚本与原始汇总数据位于 `benchmarks/bench.py`、`benchmarks/results.json` 和 `benchmarks/plot.py`。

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
├── benchmarks/              # 基准测试脚本、结果数据与绘图
├── docs/                    # 文档图片（基准图表）
└── tests/                   # pytest 用例
```

## 安装与构建

从 PyPI 安装（Windows / macOS / Linux，Python 3.10+，提供 abi3 预编译 wheel）：

```bash
pip install fast-langchain
```

从源码构建需要 Rust 工具链和 Python 3.10+。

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
