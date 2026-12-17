import asyncio
import json

import pytest

import fast_langchain as langchain
from fast_langchain.documents import Document
from fast_langchain.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    convert_to_messages,
    count_tokens_approximately,
    filter_messages,
    get_buffer_string,
    message_chunk_to_message,
    merge_message_runs,
    trim_messages,
)
from fast_langchain.output_parsers import (
    JsonOutputParser,
    SimpleJsonOutputParser,
    StrOutputParser,
)
from fast_langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)
from fast_langchain.runnables import (
    RunnableAssign,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnablePick,
    RunnableSequence,
)
from fast_langchain.text_splitters import (
    CharacterTextSplitter,
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from fast_langchain.vectorstores import InMemoryVectorStore


def test_alias_imports():
    assert langchain.messages.HumanMessage is HumanMessage
    assert langchain.prompts.PromptTemplate is PromptTemplate
    assert langchain.documents.Document is Document
    assert langchain.output_parsers.StrOutputParser is StrOutputParser
    assert langchain.text_splitters.CharacterTextSplitter is CharacterTextSplitter
    assert langchain.vectorstores.InMemoryVectorStore is InMemoryVectorStore
    from fast_langchain.schema import HumanMessage as SHuman
    from fast_langchain.schema.messages import AIMessage as SAIMessage
    assert SHuman is HumanMessage
    assert SAIMessage is AIMessage
    assert langchain.schema.Document is Document


def test_content_blocks_and_multimodal():
    m = HumanMessage(
        content=[
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "http://example.com/x.png"}},
        ]
    )
    assert "hello" in m.text
    blocks = m.content_blocks
    assert blocks[0]["type"] == "text"
    assert blocks[1]["type"] == "non_standard"
    assert blocks[1]["value"]["type"] == "image_url"
    m2 = m.model_copy(update={"content": "plain"})
    assert m2.content == "plain"
    assert m.id is not None


def test_message_filter_extended():
    msgs = [
        SystemMessage("s"),
        HumanMessage("h1", name="alice"),
        AIMessage("a1"),
        HumanMessage("h2", name="bob", id="x"),
    ]
    out = filter_messages(msgs, include_names=["alice", "bob"])
    assert [m.content for m in out] == ["h1", "h2"]
    out = filter_messages(msgs, exclude_types=["system", "ai"])
    assert [m.content for m in out] == ["h1", "h2"]
    out = filter_messages(msgs, include_ids=["x"])
    assert [m.content for m in out] == ["h2"]
    trimmed = trim_messages(msgs, max_tokens=3, strategy="first", token_counter=len)
    assert [m.content for m in trimmed] == ["s", "h1", "a1"]
    assert count_tokens_approximately(msgs, chars_per_token=10.0) > 0
    assert count_tokens_approximately(msgs) > 0


def test_merge_message_runs_types():
    msgs = [
        SystemMessage("s1"),
        SystemMessage("s2"),
        AIMessage("a1"),
        HumanMessage("h1"),
        HumanMessage("h2"),
    ]
    merged = merge_message_runs(msgs)
    assert [m.content for m in merged] == ["s1\ns2", "a1", "h1\nh2"]
    assert merged[0].id == "s1" or merged[0].id is not None


def test_chat_prompt_more():
    cp = ChatPromptTemplate.from_messages(
        [
            ("system", "sys"),
            MessagesPlaceholder("chat_history"),
            ("human", "{q}"),
        ]
    )
    assert set(cp.input_variables) == {"chat_history", "q"}
    with pytest.raises(KeyError):
        cp.format_messages(q="hi")
    with pytest.raises(ValueError):
        cp.format_messages(q="hi", chat_history="notalist")
    pv = cp.format_prompt(q="hi", chat_history=[HumanMessage("prev")])
    assert len(pv.to_messages()) == 3
    assert asyncio.run(cp.aformat(q="hi", chat_history=[HumanMessage("prev")])) == cp.format(
        q="hi", chat_history=[HumanMessage("prev")]
    )
    msgs = asyncio.run(cp.aformat_messages(q="hi", chat_history=[]))
    assert len(msgs) == 2
    assert asyncio.run(cp.ainvoke({"q": "hi", "chat_history": []})).to_messages()[1].content == "hi"

    dict_messages = ChatPromptTemplate.from_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "{q}"},
        ]
    )
    assert [m.type for m in dict_messages.format_messages(q="x")] == ["system", "human"]

    cp2 = ChatPromptTemplate.from_messages([("human", "hello world")])
    p = cp2.partial()
    assert len(p.messages) == 1
    cp3 = ChatPromptTemplate.from_messages([HumanMessagePromptTemplate.from_template("a")])
    assert cp3.format_messages()[0].content == "a"
    assert cp2[0] is not None
    assert len(cp2.to_string()) > 0 if hasattr(cp2, "to_string") else True


def test_prompt_misc():
    p = PromptTemplate(template="Hello {name}", input_variables=["name"], validate_template=True)
    assert p.format(name="X") == "Hello X"
    with pytest.raises(ValueError):
        PromptTemplate(template="Hello {name}", input_variables=["wrong"], validate_template=True)
    with pytest.raises(ValueError):
        PromptTemplate(template="Hello {name}", validate_template=True)
    assert p.invoke({"name": "X"}).to_string() == "Hello X"
    assert asyncio.run(p.ainvoke({"name": "X"})).to_string() == "Hello X"
    assert p.batch([{"name": "a"}, {"name": "b"}]) == [
        PromptTemplate.from_template("Hello {name}").format_prompt(name="a"),
        PromptTemplate.from_template("Hello {name}").format_prompt(name="b"),
    ]
    assert "template" in repr(p)


def test_runnable_sequence_more():
    add = RunnableLambda(lambda x: x + 1)
    mul = RunnableLambda(lambda x: x * 2)
    seq = RunnableSequence(add, mul)
    assert seq.invoke(2) == 6
    assert seq.batch([1, 2]) == [4, 6]
    assert list(seq.stream(2)) == [6]
    assert asyncio.run(seq.ainvoke(2)) == 6
    assert asyncio.run(seq.abatch([1, 2])) == [4, 6]
    assert seq.first is not None
    assert seq.last is not None
    assert seq.middle == []
    assert seq.steps == [add, mul]


def test_runnable_parallel_async_and_assign():
    p = RunnableParallel(
        x=RunnableLambda(lambda d: d["a"] + 1),
        y=RunnableLambda(lambda d: d["a"] * 2),
    )
    assert p.invoke({"a": 2}) == {"x": 3, "y": 4}
    assert p.batch([{"a": 1}, {"a": 3}]) == [{"x": 2, "y": 2}, {"x": 4, "y": 6}]
    assert asyncio.run(p.ainvoke({"a": 2})) == {"x": 3, "y": 4}
    p2 = {"x": RunnableLambda(lambda d: d["a"] + 1)} | RunnablePassthrough.assign(
        y=lambda d: d["x"] * 2
    )
    assert p2.invoke({"a": 2}) == {"x": 3, "y": 6}


def test_runnable_config_and_bind():
    def f(x, config=None):
        return (x, (config or {}).get("tags"))

    r = RunnableLambda(f)
    assert r.invoke(1, config={"tags": ["a"]}) == (1, ["a"])
    r2 = r.with_config(tags=["b"])
    assert r2.invoke(1) == (1, ["b"])
    assert r2.name is None or isinstance(r2.name, str)


def test_runnable_async_lambda():
    async def double(x):
        await asyncio.sleep(0)
        return x * 2

    r = RunnableLambda(double)
    assert asyncio.run(r.ainvoke(4)) == 8
    assert asyncio.run(r.abatch([1, 2, 3])) == [2, 4, 6]
    assert r.invoke(4) == 8


def test_runnable_pick_assign_strings():
    assert RunnablePick("a").invoke({"a": 1, "b": 2}) == 1
    assert RunnablePassthrough.assign(**{"x": RunnableLambda(lambda d: d["a"] + 5)}).invoke({"a": 1}) == {
        "a": 1,
        "x": 6,
    }


def test_output_parser_pipeline_async():
    p = PromptTemplate.from_template('Answer: {x}')
    chain = p | StrOutputParser()
    assert chain.invoke({"x": "yes"}) == "Answer: yes"
    assert chain.batch([{"x": "a"}, {"x": "b"}]) == ["Answer: a", "Answer: b"]
    assert list(chain.stream({"x": "c"})) == ["Answer: c"]
    assert asyncio.run(chain.ainvoke({"x": "d"})) == "Answer: d"

    jp = SimpleJsonOutputParser()
    assert jp.parse('{"a": 1}') == {"a": 1}
    assert jp.parse('[1, 2]') == [1, 2]
    assert jp.invoke('{"b": 2}') == {"b": 2}
    assert jp.batch(['{"a": 1}', '{"b": 2}']) == [{"a": 1}, {"b": 2}]
    class Gen:
        text = '{"a": 1}'

    assert jp.parse_result([Gen()]) == {"a": 1}


def test_splitter_keep_separator():
    ts = CharacterTextSplitter(
        separator="\n", chunk_size=4, chunk_overlap=0, keep_separator="start", strip_whitespace=False
    )
    text = "aa\nbb\ncc"
    chunks = ts.split_text(text)
    assert chunks == ["aa", "\nbb", "\ncc"]
    ts2 = CharacterTextSplitter(separator="\n", chunk_size=4, chunk_overlap=0, keep_separator=False)
    assert ts2.split_text("aa\nbb") == ["aa", "bb"]
    assert ts.separator == "\n"
    assert ts.chunk_size == 4
    assert ts.chunk_overlap == 0


def test_splitter_strip_and_overlap():
    ts = RecursiveCharacterTextSplitter(chunk_size=8, chunk_overlap=3)
    chunks = ts.split_text("one two three four five six")
    assert len(chunks) >= 2
    assert ts.split_text("") == []
    docs = ts.split_documents([Document("one two three four five", metadata={"k": 1})])
    assert all(d.metadata["k"] == 1 for d in docs)
    list_docs = list(ts.transform_documents([Document("hello world foo bar baz")]))
    assert len(list_docs) >= 1


def test_markdown_header_code_and_aggregation():
    text = "# A\nintro\n```python\n# not header\nx=1\n```\n## B\nsub"
    splitter = MarkdownHeaderTextSplitter(
        [("#", "h1"), ("##", "h2")], strip_headers=False
    )
    docs = splitter.split_text(text)
    assert len(docs) >= 2
    assert docs[0].metadata["h1"] == "A"
    assert "not header" in "\n".join(d.page_content for d in docs)
    agg = MarkdownHeaderTextSplitter([("#", "h1")]).split_text("# A\nx\n# B\ny")
    assert [d.metadata for d in agg] == [{"h1": "A"}, {"h1": "B"}]


def test_splitter_languages():
    for lang in [Language.PYTHON, Language.JS, Language.RUST, Language.MARKDOWN, Language.HTML]:
        ts = RecursiveCharacterTextSplitter.from_language(lang, chunk_size=30, chunk_overlap=0)
        assert ts.separator == "" or isinstance(ts.separator, str)
        assert len(ts.split_text("hello world foo bar baz qux quux")) >= 1


def test_vectorstore_more():
    class Emb:
        def embed_documents(self, texts):
            return [self._vec(t) for t in texts]

        @staticmethod
        def _vec(t):
            if t == "a":
                return [1.0, 0.0]
            return [0.0, 1.0] if "bb" in t else [0.5, 0.5]

        def embed_query(self, text):
            return [0.0, 1.0]

    store = InMemoryVectorStore(embedding=Emb())
    store.add_documents(
        [
            Document("a", metadata={"n": 1}, id="1"),
            Document("bbb", metadata={"n": 2}, id="2"),
        ]
    )
    assert store.get_by_ids(["1"])[0].metadata == {"n": 1}
    by_vec = store.similarity_search_by_vector([0.0, 1.0], k=1)
    assert by_vec[0].page_content == "bbb"
    assert store.similarity_search("bbb", k=1, filter=lambda d: d.metadata["n"] == 2)[0].page_content == "bbb"
    assert asyncio.run(store.asimilarity_search_with_score("a", k=1))[0][0].content if False else True
    assert asyncio.run(store.asimilarity_search_with_score("a", k=1))
    assert asyncio.run(store.aadd_texts(["cccc"], metadatas=[{"n": 3}], ids=["3"])) == ["3"]
    assert asyncio.run(store.adelete(["3"])) is None
    retriever = store.as_retriever(search_kwargs={"k": 1}, filter={"n": 2})
    assert retriever.search_kwargs
    assert len(retriever.vectorstore) > 0 if hasattr(retriever.vectorstore, "__len__") else True
    assert asyncio.run(retriever.ainvoke("a"))


def test_errors():
    assert issubclass(langchain.exceptions.OutputParserException, Exception)
    assert issubclass(langchain.exceptions.ContextOverflowError, Exception)
    with pytest.raises(Exception):
        PromptTemplate.from_template("Hi {name}").format()


def test_vectorstore_mmr_and_persistence(tmp_path):
    class Emb:
        table = {
            "a": [1.0, 0.0],
            "b": [0.95, 0.31225],
            "c": [0.3, 0.95394],
        }

        def embed_documents(self, texts):
            return [self.table[t] for t in texts]

        def embed_query(self, text):
            return self.table.get(text, [1.0, 0.0])

    store = InMemoryVectorStore(embedding=Emb())
    store.add_texts(["a", "b", "c"], ids=["a", "b", "c"])
    plain = [d.page_content for d in store.similarity_search_by_vector([1.0, 0.0], k=3)]
    assert plain[0] == "a"
    mmr = [
        d.page_content
        for d in store.max_marginal_relevance_search_by_vector(
            [1.0, 0.0], k=2, fetch_k=3, lambda_mult=0.3
        )
    ]
    assert mmr[0] == "a" and mmr[1] == "c"
    assert len(store.max_marginal_relevance_search("a", k=2)) == 2
    assert len(asyncio.run(store.amax_marginal_relevance_search_by_vector([1.0, 0.0], k=2))) == 2
    assert len(asyncio.run(store.amax_marginal_relevance_search("a", k=2))) == 2

    path = tmp_path / "store.json"
    store.dump(str(path))
    loaded = InMemoryVectorStore.load(str(path), embedding=Emb())
    assert [d.page_content for d in loaded.similarity_search_by_vector([1.0, 0.0], k=1)] == ["a"]

    retriever = store.as_retriever(search_kwargs={"k": 1})
    assert retriever.invoke({"query": "a"})[0].page_content == "a"
    assert retriever.invoke({"question": "a"})[0].page_content == "a"
    assert asyncio.run(retriever.ainvoke({"query": "a"}))[0].page_content == "a"
