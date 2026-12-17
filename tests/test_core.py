import asyncio

import pytest

import fast_langchain as langchain
from fast_langchain.documents import Document
from fast_langchain.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessageChunk,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    HumanMessageChunk,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    convert_to_messages,
    count_tokens_approximately,
    filter_messages,
    get_buffer_string,
    merge_message_runs,
    message_chunk_to_message,
    message_to_dict,
    messages_equal_ignoring_ids,
    messages_from_dict,
    messages_to_dict,
    trim_messages,
)
from fast_langchain.output_parsers import (
    BooleanOutputParser,
    CommaSeparatedListOutputParser,
    JsonOutputParser,
    MarkdownListOutputParser,
    NumberedListOutputParser,
    PydanticOutputParser,
    StrOutputParser,
    parse_and_check_json_markdown,
    parse_json_markdown,
)
from fast_langchain.prompt_values import ChatPromptValue, StringPromptValue
from fast_langchain.prompts import (
    AIMessagePromptTemplate,
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
    SystemMessagePromptTemplate,
    format_document,
    get_template_variables,
)
from fast_langchain.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnablePick,
    RunnableSequence,
    RunnableWithFallbacks,
    chain,
)
from fast_langchain.text_splitters import (
    CharacterTextSplitter,
    Language,
    MarkdownHeaderTextSplitter,
    MarkdownTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)
from fast_langchain.vectorstores import InMemoryVectorStore


def test_message_basics():
    m = HumanMessage("hi", name="bob", additional_kwargs={"x": 1}, id="abc")
    assert m.content == "hi"
    assert m.type == "human"
    assert m.name == "bob"
    assert m.id == "abc"
    assert m.additional_kwargs == {"x": 1}
    assert m.text == "hi"
    assert m.text() == "hi"
    assert m.dict()["content"] == "hi"
    assert "HumanMessage" in repr(m)
    assert isinstance(m, langchain.messages.BaseMessage)

    ai = AIMessage("hello", tool_calls=[{"name": "f", "args": {"a": 1}, "id": "1"}])
    assert ai.tool_calls[0]["name"] == "f"
    s = SystemMessage("sys")
    c = ChatMessage(content="chat", role="user")
    t = ToolMessage(content="res", tool_call_id="1")
    fn = FunctionMessage(content="r", name="fn")
    rm = RemoveMessage(id="abc")
    assert (s.type, c.type, t.type, fn.type, rm.type) == (
        "system", "chat", "tool", "function", "remove"
    )
    assert t.tool_call_id == "1"
    assert c.role == "user"
    assert fn.name == "fn"


def test_message_serialization():
    m = HumanMessage("hi", name="bob", id="id1")
    d = message_to_dict(m)
    assert d["type"] == "human"
    assert d["data"]["content"] == "hi"
    assert messages_from_dict([d])[0].content == "hi"
    assert messages_to_dict([m])[0]["data"]["id"] == "id1"
    j = m.to_json()
    assert j["kwargs"]["content"] == "hi"
    assert j["id"][-1] == "HumanMessage"
    assert messages_equal_ignoring_ids(m, HumanMessage("hi", name="bob"))


def test_message_chunks():
    a = HumanMessageChunk("he")
    b = HumanMessageChunk("llo")
    c = a + b
    assert isinstance(c, BaseMessageChunk)
    assert c.content == "hello"
    assert isinstance(c, HumanMessageChunk)
    assert message_chunk_to_message(a).content == "he"
    assert AIMessageChunk("x").type == "AIMessageChunk"


def test_convert_and_buffer():
    msgs = convert_to_messages(["hello", {"role": "assistant", "content": "yo"}])
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage)
    assert get_buffer_string(msgs) == "Human: hello\nAI: yo"


def test_merge_message_runs():
    merged = merge_message_runs([HumanMessage("a"), HumanMessage("b"), AIMessage("c")])
    assert len(merged) == 2
    assert merged[0].content == "a\nb"


def test_filter_and_trim_messages():
    msgs = [
        HumanMessage("1"),
        AIMessage("2"),
        HumanMessage("3"),
        AIMessage("4"),
    ]
    filtered = filter_messages(msgs, include_types=["human"])
    assert [m.content for m in filtered] == ["1", "3"]
    trimmed = trim_messages(msgs, max_tokens=2, strategy="last", token_counter=len)
    assert len(trimmed) == 2
    assert trimmed[-1].content == "4"
    assert count_tokens_approximately(msgs) > 0


def test_globals():
    assert langchain.globals.get_debug() is False
    langchain.globals.set_debug(True)
    assert langchain.globals.get_debug() is True
    langchain.globals.set_debug(False)
    langchain.globals.set_verbose(True)
    assert langchain.globals.get_verbose() is True
    langchain.globals.set_verbose(False)
    sentinel = object()
    langchain.globals.set_llm_cache(sentinel)
    assert langchain.globals.get_llm_cache() is sentinel
    langchain.globals.set_llm_cache(None)


def test_document():
    d = Document(page_content="hello", metadata={"source": "x"}, id="1")
    assert d.page_content == "hello"
    assert d.metadata == {"source": "x"}
    assert d.id == "1"
    assert d.text == "hello"
    d2 = Document(page_content="hello", metadata={"source": "x"}, id="1")
    assert d == d2
    assert d != Document(page_content="hello", metadata={"source": "x"}, id="2")
    d3 = Document("other")
    assert d != d3
    assert Document.is_lc_serializable()
    j = d.to_json()
    assert j["id"][-1] == "Document"
    assert j["kwargs"]["page_content"] == "hello"


def test_prompt_values():
    sp = StringPromptValue(text="hi")
    assert sp.to_string() == "hi"
    assert sp.to_messages()[0].content == "hi"
    cp = ChatPromptValue(messages=[HumanMessage("hi")])
    assert cp.to_string() == "Human: hi"
    assert cp.to_messages()[0].content == "hi"


def test_prompt_template():
    p = PromptTemplate.from_template("Hello {name}, {age}")
    assert p.input_variables == ["age", "name"]
    assert p.format(name="Bob", age=3) == "Hello Bob, 3"
    pv = p.invoke({"name": "Bob", "age": 3})
    assert isinstance(pv, StringPromptValue)
    assert pv.to_string() == "Hello Bob, 3"
    assert p.partial(name="Bob").format(age=3) == "Hello Bob, 3"
    assert get_template_variables("Hi {x}", "f-string") == ["x"]

    must = PromptTemplate.from_template("Hi {{name}}", template_format="mustache")
    assert must.format(name="X") == "Hi X"

    pv2 = PromptTemplate(template="Hi {{ name }}", template_format="mustache").format_prompt(name="Bob")
    assert isinstance(pv2, StringPromptValue)
    assert pv2.to_string() == "Hi Bob"

    both = PromptTemplate.from_template("A") + PromptTemplate.from_template("B")
    assert both.format() == "AB"


def test_chat_prompt_template():
    cp = ChatPromptTemplate.from_messages(
        [
            ("system", "You are {role}"),
            MessagesPlaceholder("history", optional=True),
            ("human", "{question}"),
        ]
    )
    msgs = cp.format_messages(role="bot", question="why?")
    assert len(msgs) == 2
    assert isinstance(msgs[0], SystemMessage)
    assert msgs[0].content == "You are bot"
    assert msgs[1].content == "why?"
    assert cp.format(role="bot", question="why?").startswith("System: You are bot")
    msgs2 = cp.format_messages(
        role="bot", question="why?", history=[HumanMessage("prev"), AIMessage("ans")]
    )
    assert len(msgs2) == 4
    pv = cp.invoke({"role": "bot", "question": "why?"})
    assert isinstance(pv, ChatPromptValue)
    assert len(pv.to_messages()) == 2
    partial = cp.partial(role="robot")
    assert partial.format_messages(question="hi")[0].content == "You are robot"

    t = HumanMessagePromptTemplate.from_template("Hi {name}")
    assert t.format(name="X") == HumanMessage("Hi X")
    assert AIMessagePromptTemplate.from_template("ai").format() == AIMessage("ai")
    assert SystemMessagePromptTemplate.from_template("sys").format() == SystemMessage("sys")
    cp2 = ChatPromptTemplate.from_messages([t, "text"])
    assert cp2.format_messages(name="X")[-1].content == "text"
    cp3 = cp2 + cp
    assert len(cp3.messages) > len(cp2.messages)


def test_format_document():
    d = Document(page_content="body", metadata={"source": "s"})
    p = PromptTemplate.from_template("{source}: {page_content}")
    assert format_document(d, p) == "s: body"


def test_runnable_lambda_and_sequence():
    r = RunnableLambda(lambda x: x + 1)
    assert r.invoke(1) == 2
    assert r.batch([1, 2, 3]) == [2, 3, 4]
    assert list(r.stream(1)) == [2]
    assert r(1) == 2

    seq = RunnableLambda(lambda x: x + 1) | RunnableLambda(lambda x: x * 2)
    assert isinstance(seq, RunnableSequence)
    assert seq.invoke(1) == 4
    assert list(seq.stream(1)) == [4]
    @chain
    def add_one(x):
        return x + 1

    assert add_one.invoke(1) == 2


def test_runnable_passthrough_assign_pick():
    assert RunnablePassthrough().invoke({"a": 1}) == {"a": 1}
    r = RunnablePassthrough.assign(b=lambda x: x["a"] + 1)
    assert r.invoke({"a": 1}) == {"a": 1, "b": 2}
    pick = RunnablePick(["a"])
    assert pick.invoke({"a": 1, "b": 2}) == {"a": 1}
    p = RunnableParallel(a=RunnableLambda(lambda x: x + 1), b=RunnableLambda(lambda x: x * 2))
    assert p.invoke(2) == {"a": 3, "b": 4}


def test_runnable_branch_fallback_retry_bind():
    br = RunnableBranch(
        (lambda x: x > 0, RunnableLambda(lambda x: "pos")),
        RunnableLambda(lambda x: "neg"),
    )
    assert br.invoke(1) == "pos"
    assert br.invoke(-1) == "neg"

    calls = {"n": 0}

    def flaky(x):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("fail")
        return x

    retried = RunnableLambda(flaky).with_retry(stop_after_attempt=3)
    assert retried.invoke(5) == 5
    assert calls["n"] == 3

    fb = RunnableLambda(lambda x: 1 / 0).with_fallbacks([RunnableLambda(lambda x: "ok")])
    assert isinstance(fb, RunnableWithFallbacks)
    assert fb.invoke(1) == "ok"

    bound = RunnableLambda(lambda x: x * 2).with_config(tags=["t"])
    assert bound.invoke(2) == 4


def test_prompt_pipe_parser():
    p = PromptTemplate.from_template("Hi {name}")
    pipe = p | StrOutputParser()
    assert pipe.invoke({"name": "Bob"}) == "Hi Bob"
    jp = JsonOutputParser()
    assert (PromptTemplate.from_template("{d}") | jp).invoke({"d": '{"a": 1}'}) == {"a": 1}


def test_runnable_async():
    r = RunnableLambda(lambda x: x + 1)
    assert asyncio.run(r.ainvoke(1)) == 2
    assert asyncio.run(r.abatch([1, 2])) == [2, 3]

    async def main():
        assert await r.ainvoke(2) == 3
        assert [x async for x in r.astream(3)] == [4]
        p = PromptTemplate.from_template("Hi {name}")
        assert (await (p | StrOutputParser()).ainvoke({"name": "A"})) == "Hi A"

    asyncio.run(main())


def test_runnable_errors():
    with pytest.raises(ValueError) as exc:
        RunnableLambda(lambda x: (_ for _ in ()).throw(ValueError("boom"))).invoke(1)
    assert "boom" in str(exc.value)


def test_str_and_json_parsers():
    assert StrOutputParser().parse(" hi ") == " hi "
    assert StrOutputParser().invoke(HumanMessage("hi")) == "hi"
    jp = JsonOutputParser()
    assert jp.parse('{"a": 1}') == {"a": 1}
    assert jp.parse('```json\n{"a": 2}\n```') == {"a": 2}
    assert jp.invoke('```json\n{"a": 3}\n```') == {"a": 3}
    assert isinstance(jp.get_format_instructions(), str)
    assert parse_json_markdown('{"a": 4}') == {"a": 4}
    assert parse_and_check_json_markdown('{"a": 5}', ["a"]) == {"a": 5}
    with pytest.raises(langchain.exceptions.OutputParserException):
        parse_and_check_json_markdown('{"a": 5}', ["b"])


def test_list_parsers():
    assert CommaSeparatedListOutputParser().parse("a, b, c") == ["a", "b", "c"]
    assert NumberedListOutputParser().parse("1. a\n2. b") == ["a", "b"]
    assert MarkdownListOutputParser().parse("- a\n- b\n* c") == ["a", "b", "c"]


def test_bool_parser():
    assert BooleanOutputParser().parse("yes") is True
    assert BooleanOutputParser().parse("no") is False
    assert BooleanOutputParser(true_val="Y", false_val="N").parse("Y") is True
    with pytest.raises(langchain.exceptions.OutputParserException):
        BooleanOutputParser().parse("maybe")


def test_pydantic_parser():
    pydantic = pytest.importorskip("pydantic")

    class Item(pydantic.BaseModel):
        name: str
        count: int

    parser = PydanticOutputParser(pydantic_object=Item)
    item = parser.parse('{"name": "x", "count": 2}')
    assert item.name == "x" and item.count == 2
    item = parser.invoke('```json\n{"name": "y", "count": 3}\n```')
    assert item.count == 3
    assert "json" in parser.get_format_instructions().lower()
    with pytest.raises(langchain.exceptions.OutputParserException):
        parser.parse("not json")


def test_character_splitter():
    ts = CharacterTextSplitter(separator="\n\n", chunk_size=5, chunk_overlap=0)
    assert ts.split_text("aa\n\nbb\n\ncc") == ["aa", "bb", "cc"]
    docs = ts.create_documents(["aa\n\nbb"], [{"x": 1}])
    assert len(docs) == 2
    assert docs[0].metadata == {"x": 1}
    assert ts.split_documents([Document("aa\n\nbb")])[0].page_content == "aa"

    rx = CharacterTextSplitter(separator=r"\d+", is_separator_regex=True, chunk_size=5, chunk_overlap=0)
    assert rx.split_text("abc123def") == ["abc", "def"]


def test_recursive_splitter():
    ts = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=2)
    chunks = ts.split_text("abcdefghijklmnopqrstuvwxyz")
    assert chunks[0] == "abcdefghij"
    assert all(len(c) <= 12 for c in chunks)

    ts2 = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""], chunk_size=20, chunk_overlap=0, add_start_index=True
    )
    docs = ts2.create_documents(["hello world\nnext line"])
    assert len(docs) >= 1
    assert "start_index" in docs[0].metadata


def test_from_language_and_markdown():
    ts = RecursiveCharacterTextSplitter.from_language(
        Language.PYTHON, chunk_size=20, chunk_overlap=0
    )
    chunks = ts.split_text("def foo():\n    return 1\n\ndef bar():\n    return 2")
    assert len(chunks) >= 2
    md = MarkdownTextSplitter(chunk_size=20, chunk_overlap=0)
    assert len(md.split_text("# Title\n\nsome text")) >= 1


def test_markdown_header_splitter():
    splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2")])
    docs = splitter.split_text("# A\nfoo\n## B\nbar")
    assert len(docs) == 2
    assert docs[0].metadata == {"h1": "A"}
    assert docs[1].metadata == {"h1": "A", "h2": "B"}
    assert docs[0].page_content == "foo"


def test_token_splitter():
    ts = TokenTextSplitter(chunk_size=5, chunk_overlap=1)
    chunks = ts.split_text("a b c d e f g h i j")
    assert len(chunks) >= 2
    assert chunks[0].startswith("a b")


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    @staticmethod
    def _vec(text):
        return [float(len(text)), 1.0 if "cat" in text else 0.0]


def test_in_memory_vector_store():
    store = InMemoryVectorStore(embedding=FakeEmbeddings())
    ids = store.add_texts(
        ["cat sat", "dog ran", "cat cat cat"],
        metadatas=[{"animal": "cat"}, {"animal": "dog"}, {"animal": "cat"}],
        ids=["a", "b", "c"],
    )
    assert ids == ["a", "b", "c"]
    assert len(store.store) == 3
    results = store.similarity_search("cat", k=2)
    assert len(results) == 2
    assert all(isinstance(r, Document) for r in results)
    paired = store.similarity_search_with_score("cat", k=2)
    assert len(paired) == 2
    assert paired[0][1] >= paired[1][1]
    filtered = store.similarity_search("cat", k=5, filter={"animal": "dog"})
    assert [d.page_content for d in filtered] == ["dog ran"]
    by_id = store.get_by_ids(["a", "zzz"])
    assert len(by_id) == 1 and by_id[0].page_content == "cat sat"
    assert store.delete(["a"]) is None
    assert len(store.store) == 2

    store2 = InMemoryVectorStore.from_texts(
        ["cat", "dog"], FakeEmbeddings(), metadatas=[{"n": 1}, {"n": 2}], ids=["x", "y"]
    )
    assert len(store2.store) == 2
    store2.add_documents([Document("cat again", metadata={"n": 3}, id="z")])
    assert len(store2.store) == 3
    retriever = store2.as_retriever(search_kwargs={"k": 2})
    docs = retriever.invoke("cat")
    assert len(docs) == 2
    assert asyncio.run(retriever.ainvoke("cat"))
    assert asyncio.run(store2.asimilarity_search("cat", k=1))
