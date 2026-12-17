from abc import ABC

from ._fast_langchain import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    ChatMessageChunk,
    FunctionMessage,
    FunctionMessageChunk,
    HumanMessage,
    HumanMessageChunk,
    RemoveMessage,
    SystemMessage,
    SystemMessageChunk,
    ToolMessage,
    ToolMessageChunk,
    convert_to_messages,
    count_tokens_approximately,
    filter_messages,
    get_buffer_string,
    merge_message_runs,
    message_chunk_to_message,
    message_chunk_to_message_type,
    message_to_dict,
    messages_equal_ignoring_ids,
    messages_from_dict,
    messages_to_dict,
    trim_messages,
)
from ._fast_langchain import BaseMessagePromptTemplate


class TextAccessor(str):
    """String subclass that can also be called to return itself."""

    def __call__(self):
        return str(self)


class BaseMessageChunk(ABC):
    pass


for _cls in (
    HumanMessageChunk,
    AIMessageChunk,
    SystemMessageChunk,
    ChatMessageChunk,
    ToolMessageChunk,
    FunctionMessageChunk,
):
    BaseMessageChunk.register(_cls)


_native_class_names = {
    "human": "HumanMessage",
    "ai": "AIMessage",
    "system": "SystemMessage",
    "chat": "ChatMessage",
    "tool": "ToolMessage",
    "function": "FunctionMessage",
    "remove": "RemoveMessage",
    "HumanMessageChunk": "HumanMessageChunk",
    "AIMessageChunk": "AIMessageChunk",
    "SystemMessageChunk": "SystemMessageChunk",
    "ChatMessageChunk": "ChatMessageChunk",
    "ToolMessageChunk": "ToolMessageChunk",
    "FunctionMessageChunk": "FunctionMessageChunk",
}


def _python_class_name(msg_type, kind=None, is_chunk=False):
    if isinstance(msg_type, str) and msg_type.endswith("Chunk"):
        return msg_type
    base = {
        "human": "HumanMessage",
        "ai": "AIMessage",
        "system": "SystemMessage",
        "chat": "ChatMessage",
        "tool": "ToolMessage",
        "function": "FunctionMessage",
        "remove": "RemoveMessage",
    }.get(msg_type, "BaseMessage")
    if is_chunk and base != "RemoveMessage":
        return base + "Chunk"
    return base


AnyMessage = BaseMessage
MessageLikeRepresentation = object
ToolCall = dict
InvalidToolCall = dict
ToolCallChunk = dict
UsageMetadata = dict
InputTokenDetails = dict
OutputTokenDetails = dict
ContentBlock = dict
ToolCallChunkDict = dict
ToolMessageChunkDict = dict
HumanMessageChunkDict = dict
AIMessageChunkDict = dict
SystemMessageChunkDict = dict
ChatMessageChunkDict = dict

__all__ = [
    "BaseMessage",
    "BaseMessageChunk",
    "HumanMessage",
    "AIMessage",
    "SystemMessage",
    "ChatMessage",
    "ToolMessage",
    "FunctionMessage",
    "RemoveMessage",
    "HumanMessageChunk",
    "AIMessageChunk",
    "SystemMessageChunk",
    "ChatMessageChunk",
    "ToolMessageChunk",
    "FunctionMessageChunk",
    "message_to_dict",
    "messages_to_dict",
    "messages_from_dict",
    "convert_to_messages",
    "get_buffer_string",
    "filter_messages",
    "message_chunk_to_message",
    "message_chunk_to_message_type",
    "messages_equal_ignoring_ids",
    "merge_message_runs",
    "trim_messages",
    "count_tokens_approximately",
    "TextAccessor",
    "AnyMessage",
]
