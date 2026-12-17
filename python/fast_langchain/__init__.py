"""Rust-powered drop-in replacement for LangChain core primitives.

Usage::

    import fast_langchain as langchain
"""
from . import _fast_langchain as _native
from . import (
    exceptions,
    globals,
    messages,
    documents,
    prompt_values,
    prompts,
    runnables,
    output_parsers,
    text_splitters,
    vectorstores,
    schema,
)

__version__ = "0.1.0"

__all__ = [
    "exceptions",
    "globals",
    "messages",
    "documents",
    "prompt_values",
    "prompts",
    "runnables",
    "output_parsers",
    "text_splitters",
    "vectorstores",
    "schema",
    "__version__",
]
