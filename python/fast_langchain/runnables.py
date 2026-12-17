from ._fast_langchain import (
    AsyncStream,
    Runnable,
    RunnableAssign,
    RunnableBinding,
    RunnableBranch,
    RunnableGenerator,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnablePick,
    RunnableSequence,
    RunnableWithFallbacks,
    RustStream,
    _pipe_many,

)

RunnableMap = RunnableParallel
RunnableSerializable = Runnable
RunnableConfig = dict
RunnableLike = object


def ensure_config(config=None):
    cfg = {} if config is None else dict(config)
    cfg.setdefault("tags", [])
    cfg.setdefault("metadata", {})
    cfg.setdefault("callbacks", None)
    cfg.setdefault("configurable", {})
    cfg.setdefault("recursion_limit", 25)
    return cfg


def patch_config(config, *, callbacks=None, recursion_limit=None, max_concurrency=None, run_name=None, configurable=None):
    cfg = dict(config or {})
    if callbacks is not None:
        cfg["callbacks"] = callbacks
    if recursion_limit is not None:
        cfg["recursion_limit"] = recursion_limit
    if max_concurrency is not None:
        cfg["max_concurrency"] = max_concurrency
    if run_name is not None:
        cfg["run_name"] = run_name
    if configurable is not None:
        cfg["configurable"] = {**(cfg.get("configurable") or {}), **configurable}
    return cfg


def merge_configs(*configs):
    merged = {}
    for cfg in configs:
        if not cfg:
            continue
        for key, value in cfg.items():
            if key in ("metadata", "configurable") and isinstance(value, dict):
                merged[key] = {**(merged.get(key) or {}), **value}
            elif key == "tags":
                merged[key] = list(merged.get(key) or []) + list(value or [])
            else:
                merged[key] = value
    return merged


__all__ = [
    "Runnable",
    "RunnableLambda",
    "RunnableSequence",
    "RunnableParallel",
    "RunnablePassthrough",
    "RunnableAssign",
    "RunnablePick",
    "RunnableBranch",
    "RunnableWithFallbacks",
    "RunnableBinding",
    "RunnableGenerator",
    "RunnableMap",
    "RunnableSerializable",
    "RunnableConfig",
    "RunnableLike",
    "_pipe_many",
    "RustStream",
    "AsyncStream",
    "ensure_config",
    "patch_config",
    "merge_configs",
    "chain",
]


async def _ready(value):
    return value


async def _error(exc):
    raise exc


async def _defer_method(obj, name, args=(), kwargs=None):
    """Call an async method lazily from inside a coroutine.

    Allows ``asyncio.run(chain.ainvoke(...))`` to work even though the method
    is invoked before the event loop starts.
    """
    result = getattr(obj, name)(*args, **(kwargs or {}))
    if hasattr(result, "__await__"):
        return await result
    return result


def chain(func):
    """Decorator turning a function into a RunnableLambda."""
    return RunnableLambda(func)
