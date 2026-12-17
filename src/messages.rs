use std::collections::HashSet;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyAttributeError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyAnyMethods, PyDict, PyDictMethods, PyList, PyListMethods, PyString, PyStringMethods,
    PyTuple, PyType,
};
use pyo3::IntoPyObjectExt;

use crate::util::{
    auto_id, dict_or_empty, extract_str_opt, is_auto_id, kw_get, list_or_empty, opt_any_or_none,
    opt_to_py, py_eq, require_str,
};

macro_rules! msg_new {
    ($struct:ident, $kind:expr, $chunk:expr) => {
        #[pymethods]
        impl $struct {
            #[new]
            #[pyo3(signature = (content=None, content_blocks=None, **kwargs))]
            fn new(
                py: Python<'_>,
                content: Option<&Bound<'_, PyAny>>,
                content_blocks: Option<&Bound<'_, PyAny>>,
                kwargs: Option<&Bound<'_, PyDict>>,
            ) -> PyResult<PyClassInitializer<Self>> {
                let mut base = build_base(py, $kind, content, content_blocks, kwargs, $chunk)?;
                base.is_chunk = $chunk;
                let base: $struct = $struct {};
                Ok(PyClassInitializer::from(base))
            }
        }
    };
}

macro_rules! chunk_new {
    ($struct:ident, $parent:ident, $kind:expr) => {
        #[pymethods]
        impl $struct {
            #[new]
            #[pyo3(signature = (content=None, content_blocks=None, **kwargs))]
            fn new(
                py: Python<'_>,
                content: Option<&Bound<'_, PyAny>>,
                content_blocks: Option<&Bound<'_, PyAny>>,
                kwargs: Option<&Bound<'_, PyDict>>,
            ) -> PyResult<PyClassInitializer<Self>> {
                let base = build_base(py, $kind, content, content_blocks, kwargs, true)?;
                let init = PyClassInitializer::from(base)
                    .add_subclass($parent {})
                    .add_subclass($struct {});
                Ok(init)
            }
        }
    };
}

macro_rules! human_like_new {
    ($struct:ident, $kind:expr, $chunk:expr) => {
        #[pymethods]
        impl $struct {
            #[new]
            #[pyo3(signature = (content=None, content_blocks=None, **kwargs))]
            fn new(
                py: Python<'_>,
                content: Option<&Bound<'_, PyAny>>,
                content_blocks: Option<&Bound<'_, PyAny>>,
                kwargs: Option<&Bound<'_, PyDict>>,
            ) -> PyResult<PyClassInitializer<Self>> {
                let base = build_base(py, $kind, content, content_blocks, kwargs, $chunk)?;
                Ok(PyClassInitializer::from(base).add_subclass(Self {}))
            }
        }
    };
}

#[pyclass(subclass, module = "fast_langchain.messages")]
pub struct BaseMessage {
    pub content: Py<PyAny>,
    pub additional_kwargs: Py<PyDict>,
    pub response_metadata: Py<PyDict>,
    pub msg_type: String,
    pub kind: String,
    pub is_chunk: bool,
    pub name: Option<String>,
    pub id: Option<String>,
    pub role: Option<String>,
    pub tool_call_id: Option<String>,
    pub status: Option<String>,
    pub artifact: Py<PyAny>,
    pub tool_calls: Py<PyList>,
    pub invalid_tool_calls: Py<PyList>,
    pub tool_call_chunks: Py<PyList>,
    pub usage_metadata: Py<PyAny>,
    pub chunk_position: Option<String>,
    pub extra: Py<PyDict>,
}

#[pyclass(extends = BaseMessage, subclass, module = "fast_langchain.messages")]
pub struct HumanMessage {}

#[pyclass(extends = BaseMessage, subclass, module = "fast_langchain.messages")]
pub struct AIMessage {}

#[pyclass(extends = BaseMessage, subclass, module = "fast_langchain.messages")]
pub struct SystemMessage {}

#[pyclass(extends = BaseMessage, subclass, module = "fast_langchain.messages")]
pub struct ChatMessage {}

#[pyclass(extends = BaseMessage, subclass, module = "fast_langchain.messages")]
pub struct ToolMessage {}

#[pyclass(extends = BaseMessage, subclass, module = "fast_langchain.messages")]
pub struct FunctionMessage {}

#[pyclass(extends = BaseMessage, subclass, module = "fast_langchain.messages")]
pub struct RemoveMessage {}

#[pyclass(extends = HumanMessage, module = "fast_langchain.messages")]
pub struct HumanMessageChunk {}

#[pyclass(extends = AIMessage, module = "fast_langchain.messages")]
pub struct AIMessageChunk {}

#[pyclass(extends = SystemMessage, module = "fast_langchain.messages")]
pub struct SystemMessageChunk {}

#[pyclass(extends = ChatMessage, module = "fast_langchain.messages")]
pub struct ChatMessageChunk {}

#[pyclass(extends = ToolMessage, module = "fast_langchain.messages")]
pub struct ToolMessageChunk {}

#[pyclass(extends = FunctionMessage, module = "fast_langchain.messages")]
pub struct FunctionMessageChunk {}

human_like_new!(HumanMessage, "human", false);
human_like_new!(AIMessage, "ai", false);
human_like_new!(SystemMessage, "system", false);
human_like_new!(ChatMessage, "chat", false);
human_like_new!(ToolMessage, "tool", false);
human_like_new!(FunctionMessage, "function", false);
human_like_new!(RemoveMessage, "remove", false);

chunk_new!(HumanMessageChunk, HumanMessage, "human");
chunk_new!(AIMessageChunk, AIMessage, "ai");
chunk_new!(SystemMessageChunk, SystemMessage, "system");
chunk_new!(ChatMessageChunk, ChatMessage, "chat");
chunk_new!(ToolMessageChunk, ToolMessage, "tool");
chunk_new!(FunctionMessageChunk, FunctionMessage, "function");

#[pymethods]
impl BaseMessage {
    #[new]
    #[pyo3(signature = (content=None, content_blocks=None, **kwargs))]
    fn new(
        py: Python<'_>,
        content: Option<&Bound<'_, PyAny>>,
        content_blocks: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = build_base(py, "base", content, content_blocks, kwargs, false)?;
        Ok(PyClassInitializer::from(base))
    }

    #[getter]
    fn content<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.content.bind(py).clone()
    }

    #[setter]
    fn set_content(&mut self, value: Py<PyAny>) {
        self.content = value;
    }

    #[getter]
    fn additional_kwargs<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.additional_kwargs.bind(py).clone()
    }

    #[setter]
    fn set_additional_kwargs(&mut self, value: Py<PyDict>) {
        self.additional_kwargs = value;
    }

    #[getter]
    fn response_metadata<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.response_metadata.bind(py).clone()
    }

    #[setter]
    fn set_response_metadata(&mut self, value: Py<PyDict>) {
        self.response_metadata = value;
    }

    #[getter(r#type)]
    fn get_type(&self) -> String {
        self.msg_type.clone()
    }

    #[setter(r#type)]
    fn set_type(&mut self, value: String) {
        self.msg_type = value;
    }

    #[getter]
    fn name(&self, py: Python<'_>) -> Py<PyAny> {
        opt_to_py(py, self.name.clone())
    }

    #[setter]
    fn set_name(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.name = extract_str_opt(value, "name")?;
        Ok(())
    }

    #[getter]
    fn id(&self, py: Python<'_>) -> Py<PyAny> {
        opt_to_py(py, self.id.clone())
    }

    #[setter]
    fn set_id(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.id = extract_str_opt(value, "id")?;
        Ok(())
    }

    #[getter]
    fn role(&self, py: Python<'_>) -> Py<PyAny> {
        opt_to_py(py, self.role.clone())
    }

    #[setter]
    fn set_role(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.role = extract_str_opt(value, "role")?;
        Ok(())
    }

    #[getter]
    fn tool_call_id(&self, py: Python<'_>) -> Py<PyAny> {
        opt_to_py(py, self.tool_call_id.clone())
    }

    #[setter]
    fn set_tool_call_id(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.tool_call_id = extract_str_opt(value, "tool_call_id")?;
        Ok(())
    }

    #[getter]
    fn status(&self, py: Python<'_>) -> Py<PyAny> {
        opt_to_py(py, self.status.clone())
    }

    #[setter]
    fn set_status(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.status = extract_str_opt(value, "status")?;
        Ok(())
    }

    #[getter]
    fn artifact(&self, py: Python<'_>) -> Py<PyAny> {
        self.artifact.clone_ref(py)
    }

    #[setter]
    fn set_artifact(&mut self, value: Py<PyAny>) {
        self.artifact = value;
    }

    #[getter]
    fn tool_calls<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.tool_calls.bind(py).clone()
    }

    #[setter]
    fn set_tool_calls(&mut self, value: Py<PyList>) {
        self.tool_calls = value;
    }

    #[getter]
    fn invalid_tool_calls<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.invalid_tool_calls.bind(py).clone()
    }

    #[setter]
    fn set_invalid_tool_calls(&mut self, value: Py<PyList>) {
        self.invalid_tool_calls = value;
    }

    #[getter]
    fn tool_call_chunks<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.tool_call_chunks.bind(py).clone()
    }

    #[setter]
    fn set_tool_call_chunks(&mut self, value: Py<PyList>) {
        self.tool_call_chunks = value;
    }

    #[getter]
    fn usage_metadata(&self, py: Python<'_>) -> Py<PyAny> {
        self.usage_metadata.clone_ref(py)
    }

    #[setter]
    fn set_usage_metadata(&mut self, value: Py<PyAny>) {
        self.usage_metadata = value;
    }

    #[getter]
    fn chunk_position(&self, py: Python<'_>) -> Py<PyAny> {
        opt_to_py(py, self.chunk_position.clone())
    }

    #[setter]
    fn set_chunk_position(&mut self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.chunk_position = extract_str_opt(value, "chunk_position")?;
        Ok(())
    }

    #[getter]
    fn text(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let s = self.text_content(py)?;
        let cls = py.import("fast_langchain.messages")?.getattr("TextAccessor")?;
        Ok(cls.call1((s,))?.unbind())
    }

    fn text_content(&self, py: Python<'_>) -> PyResult<String> {
        content_to_text(py, self.content.bind(py))
    }

    #[getter]
    fn content_blocks(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        content_blocks_of(self, py)
    }

    fn dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.to_pydict(py)
    }

    #[pyo3(signature = (**kwargs))]
    fn model_dump<'py>(
        &self,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let _ = kwargs;
        self.to_pydict(py)
    }

    fn model_dump_json(&self, py: Python<'_>) -> PyResult<String> {
        let d = self.to_pydict(py)?;
        let json = py.import("json")?;
        Ok(json.call_method1("dumps", (d,))?.extract::<String>()?)
    }

    #[pyo3(signature = (update=None, deep=false))]
    fn model_copy<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        update: Option<&Bound<'py, PyDict>>,
        deep: bool,
    ) -> PyResult<Py<PyAny>> {
        let base = slf.borrow();
        let mut d = base.to_pydict(py)?;
        if let Some(u) = update {
            for (k, v) in u.iter() {
                d.set_item(k, v)?;
            }
        }
        if deep {
            let copy_mod = py.import("copy")?;
            let cloned = copy_mod.call_method1("deepcopy", (&d,))?;
            let kwargs = cloned.cast::<PyDict>()?;
            let obj = slf.get_type().call((), Some(kwargs))?;
            return Ok(obj.unbind());
        }
        let obj = slf.get_type().call((), Some(&d))?;
        Ok(obj.unbind())
    }

    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let d = self.to_pydict(py)?;
        let obj = py
            .get_type::<BaseMessage>()
            .call((), Some(&d))?;
        Ok(obj.unbind())
    }

    fn to_json<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let cls_names = py.import("fast_langchain.messages")?.getattr("_native_class_names")?;
        let my_class = self.msg_type.clone();
        let name = cls_names
            .call_method1("get", (&my_class,))?
            .extract::<Option<String>>()?
            .unwrap_or_else(|| "BaseMessage".to_string());
        out.set_item("lc", 1)?;
        out.set_item("type", "constructor")?;
        out.set_item(
            "id",
            PyList::new(py, ["langchain", "schema", "messages", &name])?,
        )?;
        out.set_item("kwargs", self.to_pydict(py)?)?;
        Ok(out)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let content = self
            .content
            .bind(py)
            .repr()?
            .extract::<String>()?;
        let kwargs = self.additional_kwargs.bind(py).repr()?.extract::<String>()?;
        let meta = self.response_metadata.bind(py).repr()?.extract::<String>()?;
        let name = opt_to_py(py, self.name.clone());
        let name_s = name.bind(py).repr()?.extract::<String>()?;
        let id = opt_to_py(py, self.id.clone());
        let id_s = id.bind(py).repr()?.extract::<String>()?;
        let cls = py
            .import("fast_langchain.messages")?
            .getattr("_python_class_name")?
            .call1((self.msg_type.as_str(), self.kind.as_str(), self.is_chunk))?
            .extract::<String>()?;
        let mut s = format!(
            "{cls}(content={content}, additional_kwargs={kwargs}, response_metadata={meta}"
        );
        if self.kind == "ai" {
            let tc = self.tool_calls.bind(py).repr()?.extract::<String>()?;
            let itc = self.invalid_tool_calls.bind(py).repr()?.extract::<String>()?;
            s.push_str(&format!(", tool_calls={tc}, invalid_tool_calls={itc}"));
            let um = self.usage_metadata.bind(py).repr()?.extract::<String>()?;
            s.push_str(&format!(", usage_metadata={um}"));
        }
        if self.kind == "tool" {
            let tcid = opt_to_py(py, self.tool_call_id.clone());
            let tcid_s = tcid.bind(py).repr()?.extract::<String>()?;
            let st = opt_to_py(py, self.status.clone());
            let st_s = st.bind(py).repr()?.extract::<String>()?;
            s.push_str(&format!(", tool_call_id={tcid_s}, status={st_s}"));
        }
        if self.kind == "chat" {
            let role = opt_to_py(py, self.role.clone());
            let r = role.bind(py).repr()?.extract::<String>()?;
            s.push_str(&format!(", role={r}"));
        }
        s.push_str(&format!(", name={name_s}, id={id_s})"));
        Ok(s)
    }

    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        self.__repr__(py)
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.cast::<BaseMessage>() else {
            return Ok(false);
        };
        let o = other.borrow();
        messages_eq(self, &o, py)
    }

    #[pyo3(signature = (html=false))]
    fn pretty_repr(&self, py: Python<'_>, html: bool) -> PyResult<String> {
        let _ = html;
        let title = get_msg_title_repr(&format!("{} Message", title_case(&self.kind)));
        let mut out = title;
        if let Some(name) = &self.name {
            out.push_str(&format!("\nName: {name}"));
        }
        let text = self.text_content(py)?;
        out.push_str(&format!("\n\n{text}"));
        if self.kind == "ai" {
            let calls = self.tool_calls.bind(py);
            if !calls.is_empty() {
                out.push_str("\n\nTool Calls:");
                for tc in calls.iter() {
                    if let Ok(d) = tc.cast::<PyDict>() {
                        let name = d
                            .get_item("name")?
                            .and_then(|v| v.extract::<String>().ok())
                            .unwrap_or_default();
                        let args = d
                            .get_item("args")?
                            .map(|v| v.repr().map(|r| r.to_string()).unwrap_or_default())
                            .unwrap_or_default();
                        let id = d
                            .get_item("id")?
                            .and_then(|v| v.extract::<String>().ok())
                            .unwrap_or_default();
                        out.push_str(&format!("\n  {name}({args})"));
                        if !id.is_empty() {
                            out.push_str(&format!("\n Call ID: {id}"));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn pretty_print(&self, py: Python<'_>) -> PyResult<()> {
        let s = self.pretty_repr(py, false)?;
        let builtins = py.import("builtins")?;
        builtins.call_method1("print", (s,))?;
        Ok(())
    }

    fn __add__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let me = slf.borrow();
        if me.is_chunk {
            if let Ok(other_msg) = other.cast::<BaseMessage>() {
                let merged = merge_chunk(slf.clone(), other_msg.clone(), py)?;
                return Ok(merged);
            }
            let msg = format!(
                "unsupported operand type(s) for +: '{}' and '{}'",
                slf.get_type().name()?,
                other.get_type().name()?
            );
            return Err(PyTypeError::new_err(msg));
        }
        drop(me);
        crate::prompts::add_message_to_prompt(py, slf.clone().into_any(), other)
    }

    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let extra = self.extra.bind(py);
        if let Some(v) = extra.get_item(name)? {
            return Ok(v.unbind());
        }
        Err(PyAttributeError::new_err(format!(
            "message has no attribute '{name}'"
        )))
    }

    #[classmethod]
    fn is_lc_serializable(cls: &Bound<'_, PyType>) -> bool {
        let _ = cls;
        true
    }

    #[classmethod]
    fn get_lc_namespace(cls: &Bound<'_, PyType>) -> Vec<String> {
        let _ = cls;
        vec![
            "langchain".to_string(),
            "schema".to_string(),
            "messages".to_string(),
        ]
    }
}

impl BaseMessage {
    pub fn to_pydict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("content", self.content.bind(py))?;
        d.set_item("additional_kwargs", self.additional_kwargs.bind(py).copy()?)?;
        d.set_item(
            "response_metadata",
            self.response_metadata.bind(py).copy()?,
        )?;
        d.set_item("type", &self.msg_type)?;
        d.set_item("name", opt_to_py(py, self.name.clone()))?;
        d.set_item("id", opt_to_py(py, self.id.clone()))?;
        if self.kind == "ai" {
            d.set_item("tool_calls", self.tool_calls.bind(py))?;
            d.set_item("invalid_tool_calls", self.invalid_tool_calls.bind(py))?;
            d.set_item("usage_metadata", self.usage_metadata.bind(py))?;
            if self.is_chunk {
                d.set_item("tool_call_chunks", self.tool_call_chunks.bind(py))?;
            }
        }
        if self.kind == "chat" {
            d.set_item("role", opt_to_py(py, self.role.clone()))?;
        }
        if self.kind == "tool" {
            d.set_item("tool_call_id", opt_to_py(py, self.tool_call_id.clone()))?;
            d.set_item("status", opt_to_py(py, self.status.clone()))?;
            d.set_item("artifact", self.artifact.clone_ref(py))?;
        }
        if self.kind == "remove" {
            // RemoveMessage only carries id and empty content
            d.set_item("content", "")?;
        }
        for (k, v) in self.extra.bind(py).iter() {
            d.set_item(k, v)?;
        }
        Ok(d)
    }
}

fn build_base(
    py: Python<'_>,
    kind: &str,
    content_pos: Option<&Bound<'_, PyAny>>,
    content_blocks: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
    is_chunk: bool,
) -> PyResult<BaseMessage> {
    let content = if let Some(cb) = content_blocks {
        if cb.is_none() {
            resolve_content(py, content_pos, kwargs)?
        } else {
            cb.clone().unbind()
        }
    } else {
        resolve_content(py, content_pos, kwargs)?
    };

    let additional_kwargs = dict_or_empty(py, kw_get(kwargs, "additional_kwargs")?.as_ref())?;
    let response_metadata =
        dict_or_empty(py, kw_get(kwargs, "response_metadata")?.as_ref())?;

    let default_type = match (kind, is_chunk) {
        ("human", false) => "human",
        ("human", true) => "HumanMessageChunk",
        ("ai", false) => "ai",
        ("ai", true) => "AIMessageChunk",
        ("system", false) => "system",
        ("system", true) => "SystemMessageChunk",
        ("chat", false) => "chat",
        ("chat", true) => "ChatMessageChunk",
        ("tool", false) => "tool",
        ("tool", true) => "ToolMessageChunk",
        ("function", false) => "function",
        ("function", true) => "FunctionMessageChunk",
        ("remove", false) => "remove",
        _ => "base",
    };
    let msg_type = match kw_get(kwargs, "type")? {
        Some(v) if !v.is_none() => v.extract::<String>().unwrap_or_else(|_| default_type.into()),
        _ => default_type.to_string(),
    };
    let msg_type = if kind == "base" { msg_type } else { default_type.to_string() };
    let _ = msg_type;

    let name = extract_str_opt(kw_get(kwargs, "name")?.as_ref(), "name")?;

    let id_present = match kwargs {
        Some(d) => d.contains("id")?,
        None => false,
    };
    let id = if kind == "remove" {
        let v = kw_get(kwargs, "id")?;
        match v {
            Some(v) if !v.is_none() => extract_str_opt(Some(&v), "id")?,
            _ => {
                return Err(PyValueError::new_err(
                    "RemoveMessage requires an 'id'",
                ))
            }
        }
    } else if id_present {
        extract_str_opt(kw_get(kwargs, "id")?.as_ref(), "id")?
    } else {
        Some(auto_id())
    };

    if kind == "remove" {
        if let Some(c) = kw_get(kwargs, "content")? {
            if !c.is_none() && c.is_truthy()? {
                return Err(PyValueError::new_err(
                    "RemoveMessage does not support 'content' field.",
                ));
            }
        }
        if !content.bind(py).is_none() && content.bind(py).is_truthy()? {
            return Err(PyValueError::new_err(
                "RemoveMessage does not support 'content' field.",
            ));
        }
    }

    let role = if kind == "chat" {
        let r = extract_str_opt(kw_get(kwargs, "role")?.as_ref(), "role")?;
        Some(r.unwrap_or_default())
    } else {
        extract_str_opt(kw_get(kwargs, "role")?.as_ref(), "role")?
    };

    let tool_call_id = extract_str_opt(kw_get(kwargs, "tool_call_id")?.as_ref(), "tool_call_id")?;
    if kind == "tool" && tool_call_id.is_none() {
        // LangChain requires tool_call_id on ToolMessage
        if !is_chunk || kw_get(kwargs, "tool_call_id")?.is_none() {
            return Err(PyTypeError::new_err(
                "ToolMessage requires 'tool_call_id'",
            ));
        }
    }
    let status = if kind == "tool" {
        Some(
            extract_str_opt(kw_get(kwargs, "status")?.as_ref(), "status")?
                .unwrap_or_else(|| "success".to_string()),
        )
    } else {
        extract_str_opt(kw_get(kwargs, "status")?.as_ref(), "status")?
    };
    let artifact = opt_any_or_none(py, kw_get(kwargs, "artifact")?.as_ref());
    let tool_calls = list_or_empty(py, kw_get(kwargs, "tool_calls")?.as_ref())?;
    let invalid_tool_calls = list_or_empty(py, kw_get(kwargs, "invalid_tool_calls")?.as_ref())?;
    let tool_call_chunks = list_or_empty(py, kw_get(kwargs, "tool_call_chunks")?.as_ref())?;
    let usage_metadata = opt_any_or_none(py, kw_get(kwargs, "usage_metadata")?.as_ref());
    let chunk_position = extract_str_opt(kw_get(kwargs, "chunk_position")?.as_ref(), "chunk_position")?;

    // extras: any kwargs not consumed above
    let known: HashSet<&str> = [
        "content",
        "content_blocks",
        "additional_kwargs",
        "response_metadata",
        "type",
        "name",
        "id",
        "role",
        "tool_call_id",
        "status",
        "artifact",
        "tool_calls",
        "invalid_tool_calls",
        "tool_call_chunks",
        "usage_metadata",
        "chunk_position",
    ]
    .into_iter()
    .collect();
    let extra = PyDict::new(py);
    if let Some(d) = kwargs {
        for (k, v) in d.iter() {
            if let Ok(key) = k.extract::<String>() {
                if !known.contains(key.as_str()) {
                    extra.set_item(k, v)?;
                }
            }
        }
    }

    let content = if kind == "remove" {
        PyString::new(py, "").into_any().unbind()
    } else {
        content
    };

    Ok(BaseMessage {
        content,
        additional_kwargs,
        response_metadata,
        msg_type: default_type.to_string(),
        kind: kind.to_string(),
        is_chunk,
        name,
        id,
        role,
        tool_call_id,
        status,
        artifact,
        tool_calls,
        invalid_tool_calls,
        tool_call_chunks,
        usage_metadata,
        chunk_position,
        extra: extra.unbind(),
    })
}

fn resolve_content(
    py: Python<'_>,
    content_pos: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if let Some(c) = content_pos {
        return Ok(c.clone().unbind());
    }
    if let Some(c) = kw_get(kwargs, "content")? {
        return Ok(c.unbind());
    }
    Ok(PyString::new(py, "").into_any().unbind())
}

impl BaseMessage {
    pub fn clone_ref_all(&self, py: Python<'_>) -> BaseMessage {
        BaseMessage {
            content: self.content.clone_ref(py),
            additional_kwargs: self.additional_kwargs.clone_ref(py),
            response_metadata: self.response_metadata.clone_ref(py),
            msg_type: self.msg_type.clone(),
            kind: self.kind.clone(),
            is_chunk: self.is_chunk,
            name: self.name.clone(),
            id: self.id.clone(),
            role: self.role.clone(),
            tool_call_id: self.tool_call_id.clone(),
            status: self.status.clone(),
            artifact: self.artifact.clone_ref(py),
            tool_calls: self.tool_calls.clone_ref(py),
            invalid_tool_calls: self.invalid_tool_calls.clone_ref(py),
            tool_call_chunks: self.tool_call_chunks.clone_ref(py),
            usage_metadata: self.usage_metadata.clone_ref(py),
            chunk_position: self.chunk_position.clone(),
            extra: self.extra.clone_ref(py),
        }
    }
}

pub fn content_to_text(py: Python<'_>, content: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = content.cast::<PyString>() {
        return Ok(s.to_str()?.to_string());
    }
    if let Ok(list) = content.cast::<PyList>() {
        let mut out = String::new();
        for item in list.iter() {
            if let Ok(s) = item.cast::<PyString>() {
                out.push_str(s.to_str()?);
            } else if let Ok(d) = item.cast::<PyDict>() {
                let is_text = d
                    .get_item("type")?
                    .map(|v| v.extract::<String>().ok().as_deref() == Some("text"))
                    .unwrap_or(false);
                if is_text {
                    if let Some(t) = d.get_item("text")? {
                        if let Ok(s) = t.cast::<PyString>() {
                            out.push_str(s.to_str()?);
                        }
                    }
                }
            }
        }
        return Ok(out);
    }
    if content.is_none() {
        return Ok(String::new());
    }
    Ok(content.str()?.to_str()?.to_string())
}

fn content_blocks_of(msg: &BaseMessage, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let blocks = PyList::empty(py);
    let content = msg.content.bind(py);
    if let Ok(s) = content.cast::<PyString>() {
        let text = s.to_str()?;
        if !text.is_empty() {
            let d = PyDict::new(py);
            d.set_item("type", "text")?;
            d.set_item("text", text)?;
            blocks.append(d)?;
        }
    } else if let Ok(list) = content.cast::<PyList>() {
        for item in list.iter() {
            if let Ok(s) = item.cast::<PyString>() {
                let d = PyDict::new(py);
                d.set_item("type", "text")?;
                d.set_item("text", s)?;
                blocks.append(d)?;
            } else if let Ok(d) = item.cast::<PyDict>() {
                let ty = d.get_item("type")?.and_then(|v| v.extract::<String>().ok());
                let has_source_type = d.contains("source_type")?;
                match ty.as_deref() {
                    Some(t)
                        if !has_source_type
                            && matches!(
                                t,
                                "text"
                                    | "reasoning"
                                    | "image"
                                    | "audio"
                                    | "video"
                                    | "file"
                                    | "plain_text"
                                    | "tool_call"
                                    | "tool_call_chunk"
                                    | "server_tool_call"
                                    | "server_tool_call_chunk"
                                    | "server_tool_result"
                                    | "tool_result"
                                    | "invalid_tool_call"
                                    | "citation"
                                    | "non_standard"
                            ) =>
                    {
                        blocks.append(item)?;
                    }
                    _ => {
                        let nb = PyDict::new(py);
                        nb.set_item("type", "non_standard")?;
                        nb.set_item("value", item)?;
                        blocks.append(nb)?;
                    }
                }
            } else {
                let nb = PyDict::new(py);
                nb.set_item("type", "non_standard")?;
                nb.set_item("value", item)?;
                blocks.append(nb)?;
            }
        }
    }
    if msg.kind == "ai" {
        let calls = msg.tool_calls.bind(py);
        for tc in calls.iter() {
            if let Ok(d) = tc.cast::<PyDict>() {
                let has_id = d
                    .get_item("id")?
                    .and_then(|v| v.extract::<String>().ok())
                    .unwrap_or_default();
                let existing = blocks.iter().any(|b| {
                    if let Ok(bd) = b.cast::<PyDict>() {
                        bd.get_item("type")
                            .ok()
                            .flatten()
                            .and_then(|v| v.extract::<String>().ok())
                            .as_deref()
                            == Some("tool_use")
                            && bd
                                .get_item("id")
                                .ok()
                                .flatten()
                                .and_then(|v| v.extract::<String>().ok())
                                .as_deref()
                                == Some(has_id.as_str())
                    } else {
                        false
                    }
                });
                if !existing {
                    let name = d
                        .get_item("name")?
                        .and_then(|v| v.extract::<String>().ok())
                        .unwrap_or_default();
                    let args = d.get_item("args")?.map(|v| v.unbind()).unwrap_or_else(|| py.None());
                    let b = PyDict::new(py);
                    b.set_item("type", "tool_use")?;
                    b.set_item("id", has_id)?;
                    b.set_item("name", name)?;
                    b.set_item("input", args)?;
                    blocks.append(b)?;
                }
            }
        }
    }
    Ok(blocks.unbind().into_any())
}

fn title_case(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
        None => String::new(),
    }
}

pub fn get_msg_title_repr(title: &str) -> String {
    let padded = format!(" {title} ");
    let sep_len = (80usize.saturating_sub(padded.chars().count())) / 2;
    let sep = "=".repeat(sep_len);
    let second = if padded.chars().count() % 2 == 0 {
        sep.clone()
    } else {
        format!("{sep}=")
    };
    format!("{sep}{padded}{second}")
}

pub fn messages_eq(a: &BaseMessage, b: &BaseMessage, py: Python<'_>) -> PyResult<bool> {
    if a.kind != b.kind || a.is_chunk != b.is_chunk {
        return Ok(false);
    }
    if a.kind == "remove" {
        if a.id != b.id {
            return Ok(false);
        }
    }
    if !py_eq(a.content.bind(py), b.content.bind(py))? {
        return Ok(false);
    }
    if !py_eq(a.additional_kwargs.bind(py), b.additional_kwargs.bind(py))? {
        return Ok(false);
    }
    if !py_eq(a.response_metadata.bind(py), b.response_metadata.bind(py))? {
        return Ok(false);
    }
    if a.name != b.name {
        return Ok(false);
    }
    if a.role != b.role {
        return Ok(false);
    }
    if a.kind == "ai" {
        if !py_eq(a.tool_calls.bind(py), b.tool_calls.bind(py))? {
            return Ok(false);
        }
        if !py_eq(
            a.invalid_tool_calls.bind(py),
            b.invalid_tool_calls.bind(py),
        )? {
            return Ok(false);
        }
        if !py_eq(a.usage_metadata.bind(py), b.usage_metadata.bind(py))? {
            return Ok(false);
        }
        if a.is_chunk && !py_eq(a.tool_call_chunks.bind(py), b.tool_call_chunks.bind(py))? {
            return Ok(false);
        }
    }
    if a.kind == "tool" {
        if a.tool_call_id != b.tool_call_id || a.status != b.status {
            return Ok(false);
        }
        if !py_eq(a.artifact.bind(py), b.artifact.bind(py))? {
            return Ok(false);
        }
    }
    let a_auto = a.id.as_deref().map(is_auto_id).unwrap_or(false);
    let b_auto = b.id.as_deref().map(is_auto_id).unwrap_or(false);
    if !(a_auto || b_auto) && a.id != b.id {
        return Ok(false);
    }
    if a_auto && b_auto {
        // ignore generated ids
    }
    Ok(true)
}

fn merge_py_dicts<'py>(
    left: &Bound<'py, PyDict>,
    right: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = left.copy()?;
    for (k, rv) in right.iter() {
        if let Some(lv) = out.get_item(&k)? {
            let merged = merge_py_value(&lv, &rv)?;
            out.set_item(&k, merged)?;
        } else {
            out.set_item(&k, rv)?;
        }
    }
    Ok(out)
}

fn merge_py_value<'py>(
    lv: &Bound<'py, PyAny>,
    rv: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = lv.py();
    if let (Ok(ld), Ok(rd)) = (lv.cast::<PyDict>(), rv.cast::<PyDict>()) {
        return Ok(merge_py_dicts(ld, rd)?.into_any());
    }
    if let (Ok(ll), Ok(rl)) = (lv.cast::<PyList>(), rv.cast::<PyList>()) {
        let items: Vec<Bound<'py, PyAny>> = ll.iter().chain(rl.iter()).collect();
        return Ok(PyList::new(py, items)?.into_any());
    }
    if rv.is_none() {
        return Ok(lv.clone());
    }
    Ok(rv.clone())
}

fn add_usage_metadata<'py>(
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if left.is_none() {
        return Ok(right.clone());
    }
    if right.is_none() {
        return Ok(left.clone());
    }
    if let (Ok(ld), Ok(rd)) = (left.cast::<PyDict>(), right.cast::<PyDict>()) {
        let out = ld.copy()?;
        for (k, rv) in rd.iter() {
            if let Some(lv) = out.get_item(&k)? {
                if let (Ok(li), Ok(ri)) = (lv.extract::<i64>(), rv.extract::<i64>()) {
                    out.set_item(k, li + ri)?;
                    continue;
                }
                if let (Ok(ld2), Ok(rd2)) = (lv.cast::<PyDict>(), rv.cast::<PyDict>()) {
                    out.set_item(k, add_usage_metadata(&ld2, &rd2)?)?;
                    continue;
                }
                out.set_item(k, rv)?;
            } else {
                out.set_item(k, rv)?;
            }
        }
        return Ok(out.into_any());
    }
    Ok(right.clone())
}

fn merge_content<'py>(
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = left.py();
    if let (Ok(ls), Ok(rs)) = (left.cast::<PyString>(), right.cast::<PyString>()) {
        let s = format!("{}{}", ls.to_str()?, rs.to_str()?);
        return Ok(PyString::new(py, &s).into_any());
    }
    if let Ok(ll) = left.cast::<PyList>() {
        let out = PyList::new(py, ll.iter())?;
        if let Ok(rs) = right.cast::<PyString>() {
            if out.is_empty() {
                if !rs.to_str()?.is_empty() {
                    out.append(rs)?;
                }
            } else {
                let last = out.get_item(out.len() - 1)?;
                if let Ok(last_s) = last.cast::<PyString>() {
                    let merged = format!("{}{}", last_s.to_str()?, rs.to_str()?);
                    out.set_item(out.len() - 1, PyString::new(py, &merged))?;
                } else if !rs.to_str()?.is_empty() {
                    out.append(rs)?;
                }
            }
            return Ok(out.into_any());
        }
        if let Ok(rl) = right.cast::<PyList>() {
            for item in rl.iter() {
                out.append(item)?;
            }
            return Ok(out.into_any());
        }
    }
    if let Ok(ls) = left.cast::<PyString>() {
        if let Ok(rl) = right.cast::<PyList>() {
            let mut items: Vec<Bound<'py, PyAny>> = vec![ls.clone().into_any()];
            items.extend(rl.iter());
            return Ok(PyList::new(py, items)?.into_any());
        }
    }
    Ok(right.clone())
}

fn merge_chunk<'py>(
    slf: Bound<'py, BaseMessage>,
    other: Bound<'py, BaseMessage>,
    py: Python<'py>,
) -> PyResult<Py<PyAny>> {
    let a = slf.borrow();
    let b = other.borrow();
    if a.kind != b.kind {
        return Err(PyTypeError::new_err(format!(
            "unsupported operand type(s) for +: '{}' and '{}'",
            slf.get_type().name()?,
            other.get_type().name()?
        )));
    }
    if a.kind == "chat" && a.role != b.role {
        return Err(PyValueError::new_err(
            "Cannot concatenate ChatMessageChunks with different roles.",
        ));
    }
    if a.kind == "function" && a.name != b.name {
        return Err(PyValueError::new_err(
            "Cannot concatenate FunctionMessageChunks with different names.",
        ));
    }
    let content = merge_content(a.content.bind(py), b.content.bind(py))?;
    let additional_kwargs = merge_py_dicts(a.additional_kwargs.bind(py), b.additional_kwargs.bind(py))?;
    let response_metadata = merge_py_dicts(a.response_metadata.bind(py), b.response_metadata.bind(py))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("content", content)?;
    kwargs.set_item("additional_kwargs", additional_kwargs)?;
    kwargs.set_item("response_metadata", response_metadata)?;
    if let Some(name) = a.name.clone().or_else(|| b.name.clone()) {
        kwargs.set_item("name", name)?;
    }
    if let Some(id) = a.id.clone().or_else(|| b.id.clone()) {
        kwargs.set_item("id", id)?;
    }
    if a.kind == "ai" {
        let tc = merge_py_value(a.tool_calls.bind(py), b.tool_calls.bind(py))?;
        let itc = merge_py_value(
            a.invalid_tool_calls.bind(py),
            b.invalid_tool_calls.bind(py),
        )?;
        let tcc = merge_py_value(
            a.tool_call_chunks.bind(py),
            b.tool_call_chunks.bind(py),
        )?;
        kwargs.set_item("tool_calls", tc)?;
        kwargs.set_item("invalid_tool_calls", itc)?;
        kwargs.set_item("tool_call_chunks", tcc)?;
        let usage = add_usage_metadata(a.usage_metadata.bind(py), b.usage_metadata.bind(py))?;
        kwargs.set_item("usage_metadata", usage)?;
    }
    if a.kind == "chat" {
        kwargs.set_item("role", a.role.clone().unwrap_or_default())?;
    }
    if a.kind == "tool" {
        if let Some(v) = a.tool_call_id.clone() {
            kwargs.set_item("tool_call_id", v)?;
        }
        let status = if a.status.as_deref() == Some("error") || b.status.as_deref() == Some("error") {
            "error"
        } else {
            "success"
        };
        kwargs.set_item("status", status)?;
        if !a.artifact.bind(py).is_none() {
            kwargs.set_item("artifact", a.artifact.clone_ref(py))?;
        }
    }
    let cls = slf.get_type();
    let obj = cls.call((), Some(&kwargs))?;
    Ok(obj.unbind())
}

// ---------------------------------------------------------------------------
// Message utility functions
// ---------------------------------------------------------------------------

pub fn message_to_dict_py(py: Python<'_>, msg: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let m = msg.cast::<BaseMessage>().map_err(|_| {
        PyTypeError::new_err("message_to_dict expects a BaseMessage")
    })?;
    let b = m.borrow();
    let out = PyDict::new(py);
    out.set_item("type", &b.msg_type)?;
    out.set_item("data", b.to_pydict(py)?)?;
    Ok(out.unbind().into_any())
}

#[pyfunction]
pub fn message_to_dict(py: Python<'_>, message: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    message_to_dict_py(py, message)
}

#[pyfunction]
pub fn messages_to_dict(py: Python<'_>, messages: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let out = PyList::empty(py);
    for m in messages.try_iter()? {
        out.append(message_to_dict_py(py, &m?)?)?;
    }
    Ok(out.unbind().into_any())
}

pub fn create_message_by_type(
    py: Python<'_>,
    message_type: &str,
    content: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let modu = py.import("fast_langchain.messages")?;
    let (cls_name, mapped_type) = match message_type {
        "human" | "user" | "HumanMessage" => ("HumanMessage", "human"),
        "ai" | "assistant" | "AIMessage" => ("AIMessage", "ai"),
        "system" | "developer" | "SystemMessage" => ("SystemMessage", "system"),
        "function" | "FunctionMessage" => ("FunctionMessage", "function"),
        "tool" | "ToolMessage" => ("ToolMessage", "tool"),
        "chat" | "ChatMessage" => ("ChatMessage", "chat"),
        "remove" | "RemoveMessage" => ("RemoveMessage", "remove"),
        "AIMessageChunk" => ("AIMessageChunk", "ai"),
        "HumanMessageChunk" => ("HumanMessageChunk", "human"),
        "SystemMessageChunk" => ("SystemMessageChunk", "system"),
        "ChatMessageChunk" => ("ChatMessageChunk", "chat"),
        "ToolMessageChunk" => ("ToolMessageChunk", "tool"),
        "FunctionMessageChunk" => ("FunctionMessageChunk", "function"),
        other => {
            return Err(PyValueError::new_err(format!(
                "Unexpected message type: '{other}'"
            )))
        }
    };
    let cls = modu.getattr(cls_name)?;
    let kw = PyDict::new(py);
    if let Some(d) = kwargs {
        for (k, v) in d.iter() {
            if let Ok(ks) = k.extract::<String>() {
                if ks == "type" || ks == "content" {
                    continue;
                }
                kw.set_item(k, v)?;
            }
        }
    }
    let content_obj = match content {
        Some(c) => c.clone(),
        None => PyString::new(py, "").into_any(),
    };
    let content_obj = if mapped_type == "remove" {
        PyString::new(py, "").into_any()
    } else {
        content_obj
    };
    let args = PyTuple::new(py, [content_obj])?;
    let obj = cls.call(args, Some(&kw))?;
    Ok(obj.unbind())
}

pub fn convert_one_message(py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if item.is_instance_of::<BaseMessage>() {
        return Ok(item.clone().unbind());
    }
    let modu = py.import("fast_langchain.messages")?;
    // Message prompt templates are handled in prompts module.
    if item.hasattr("format_messages")? && !item.is_instance_of::<PyDict>() && !item.is_instance_of::<PyList>() {
        let cls = modu.getattr("BaseMessagePromptTemplate")?;
        if item.is_instance(&cls).unwrap_or(false) {
            return Ok(item.clone().unbind());
        }
    }
    if let Ok(s) = item.cast::<PyString>() {
        let content = PyString::new(py, s.to_str()?);
        return create_message_by_type(py, "human", Some(content.as_any()), None);
    }
    if let Ok(d) = item.cast::<PyDict>() {
        let mut data = d.copy()?;
        // lc constructor wire format
        if data.get_item("lc")?.and_then(|v| v.extract::<i64>().ok()) == Some(1)
            && data.get_item("type")?.and_then(|v| v.extract::<String>().ok()).as_deref()
                == Some("constructor")
        {
            if let (Some(id), Some(kw)) = (
                data.get_item("id")?.and_then(|v| v.cast::<PyList>().ok().cloned()),
                data.get_item("kwargs")?.and_then(|v| v.cast::<PyDict>().ok().cloned()),
            ) {
                let idlen = id.len();
                if idlen > 0 {
                    if let Some(last) = id.get_item(idlen - 1).ok() {
                        if let Ok(name) = last.extract::<String>() {
                            let newd = kw.copy()?;
                            newd.set_item("type", name)?;
                            return convert_one_message(py, newd.as_any());
                        }
                    }
                }
            }
        }
        let msg_type = match data.get_item("role")? {
            Some(v) => {
                data.del_item("role")?;
                v.extract::<String>()?
            }
            None => match data.get_item("type")? {
                Some(v) => {
                    data.del_item("type")?;
                    v.extract::<String>()?
                }
                None => {
                    return Err(PyValueError::new_err(
                        "Message dict must contain 'role' and 'content' keys",
                    ))
                }
            },
        };
        let content_opt = data.get_item("content")?;
        if let Some(c) = &content_opt {
            data.del_item("content")?;
        }
        let content = content_opt.unwrap_or_else(|| PyString::new(py, "").into_any());
        let content = if content.is_none() || content.is_truthy()? {
            content
        } else {
            PyString::new(py, "").into_any()
        };
        // OpenAI tool_call format normalization
        if let Some(tcs) = data.get_item("tool_calls")? {
            if !tcs.is_none() {
                let normalized = normalize_tool_calls(py, &tcs)?;
                data.set_item("tool_calls", normalized)?;
            }
        }
        return create_message_by_type(py, &msg_type, Some(&content), Some(&data));
    }
    if let Ok(tuple) = item.cast::<PyTuple>() {
        let len = tuple.len();
        if len >= 2 {
            let role = tuple.get_item(0)?.extract::<String>()?;
            let content = tuple.get_item(1)?;
            let kw = if len >= 3 && tuple.get_item(2)?.is_instance_of::<PyDict>() {
                Some(tuple.get_item(2)?.cast::<PyDict>().unwrap().clone())
            } else {
                None
            };
            return create_message_by_type(py, &role, Some(&content), kw.as_ref());
        }
        return Err(not_implemented());
    }
    if let Ok(list) = item.cast::<PyList>() {
        let len = list.len();
        if len == 2 {
            let role = list.get_item(0)?.extract::<String>()?;
            let content = list.get_item(1)?;
            return create_message_by_type(py, &role, Some(&content), None);
        }
        return Err(not_implemented());
    }
    Err(crate::exceptions::message_coercion_error(
        py,
        &format!("Unsupported message type: {}", item.get_type().name()?),
    ))
}

fn normalize_tool_calls(py: Python<'_>, tcs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let out = PyList::empty(py);
    for tc in tcs.try_iter()? {
        let tc = tc?;
        if let Ok(d) = tc.cast::<PyDict>() {
            if let Some(func) = d.get_item("function")? {
                if let Ok(fd) = func.cast::<PyDict>() {
                    let name = fd.get_item("name")?.and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
                    let args_v = fd.get_item("arguments")?;
                    let args = match args_v {
                        Some(v) if v.is_instance_of::<PyString>() => {
                            let s = v.extract::<String>()?;
                            py.import("json")?.call_method1("loads", (s,))?.unbind().into_any()
                        }
                        Some(v) => v.unbind().into_any(),
                        None => PyDict::new(py).into_any().unbind(),
                    };
                    let id = d.get_item("id")?.map(|v| v.unbind()).unwrap_or_else(|| py.None());
                    let nd = PyDict::new(py);
                    nd.set_item("name", name)?;
                    nd.set_item("args", args)?;
                    nd.set_item("id", id)?;
                    nd.set_item("type", "tool_call")?;
                    out.append(nd)?;
                    continue;
                }
            }
        }
        out.append(tc)?;
    }
    Ok(out.unbind().into_any())
}

#[pyfunction]
#[pyo3(signature = (messages, human_prefix="Human", ai_prefix="AI", *, system_prefix="System", function_prefix="Function", tool_prefix="Tool", message_separator="\n", format="prefix"))]
pub fn get_buffer_string(
    py: Python<'_>,
    messages: &Bound<'_, PyAny>,
    human_prefix: &str,
    ai_prefix: &str,
    system_prefix: &str,
    function_prefix: &str,
    tool_prefix: &str,
    message_separator: &str,
    format: &str,
) -> PyResult<String> {
    let mut parts: Vec<String> = Vec::new();
    for item in messages.try_iter()? {
        let item = item?;
        let m = convert_one_message(py, &item)?;
        let mb = m.bind(py).cast::<BaseMessage>()?;
        let b = mb.borrow();
        let role_label = match b.kind.as_str() {
            "human" => human_prefix.to_string(),
            "ai" => ai_prefix.to_string(),
            "system" => system_prefix.to_string(),
            "function" => function_prefix.to_string(),
            "tool" => tool_prefix.to_string(),
            "chat" => b.role.clone().unwrap_or_default(),
            other => {
                return Err(PyValueError::new_err(format!(
                    "Got unsupported message type: {other}"
                )))
            }
        };
        let content = b.text_content(py)?;
        if format == "xml" {
            let esc = xml_escape(&content);
            let mut msg = format!(
                "<message type=\"{}\">{}</message>",
                xml_escape(&role_label.to_lowercase()),
                esc
            );
            if b.kind == "ai" {
                let calls = b.tool_calls.bind(py);
                if !calls.is_empty() {
                    let mut lines = vec![format!("<message type=\"{}\">", xml_escape(&role_label.to_lowercase()))];
                    if !esc.is_empty() {
                        lines.push(format!("  <content>{esc}</content>"));
                    }
                    for tc in calls.iter() {
                        if let Ok(d) = tc.cast::<PyDict>() {
                            let id = d.get_item("id")?.and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
                            let id = if id.len() > 64 { format!("{}...", &id[..64]) } else { id };
                            let name = d.get_item("name")?.and_then(|v| v.extract::<String>().ok()).unwrap_or_default();
                            let args = d.get_item("args")?.map(|v| v.str().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()).unwrap_or_else(|| "{}".into());
                            lines.push(format!(
                                "  <tool_call id=\"{}\" name=\"{}\">{}</tool_call>",
                                xml_escape(&id),
                                xml_escape(&name),
                                xml_escape(&args)
                            ));
                        }
                    }
                    lines.push("</message>".to_string());
                    msg = lines.join("\n");
                }
            }
            parts.push(msg);
        } else {
            let mut s = format!("{role_label}: {content}");
            if b.kind == "ai" {
                let calls = b.tool_calls.bind(py);
                if !calls.is_empty() {
                    s.push_str(&calls.str()?.to_string_lossy());
                } else if let Some(fc) = b.additional_kwargs.bind(py).get_item("function_call")? {
                    s.push_str(&fc.str()?.to_string_lossy());
                }
            }
            parts.push(s);
        }
    }
    Ok(parts.join(message_separator))
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[pyfunction]
#[pyo3(signature = (messages, include_names=None, exclude_names=None, include_types=None, exclude_types=None, include_ids=None, exclude_ids=None, exclude_tool_calls=None))]
pub fn filter_messages(
    py: Python<'_>,
    messages: &Bound<'_, PyAny>,
    include_names: Option<Vec<String>>,
    exclude_names: Option<Vec<String>>,
    include_types: Option<Vec<Py<PyAny>>>,
    exclude_types: Option<Vec<Py<PyAny>>>,
    include_ids: Option<Vec<String>>,
    exclude_ids: Option<Vec<String>>,
    exclude_tool_calls: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let msgs = convert_to_messages_bound(py, messages)?;
    let out = PyList::empty(py);
    let excl_tc_bool = exclude_tool_calls
        .map(|v| v.is_instance_of::<pyo3::types::PyBool>() && v.is_truthy().unwrap_or(false))
        .unwrap_or(false);
    let excl_tc_set: Option<HashSet<String>> = exclude_tool_calls.and_then(|v| {
        if excl_tc_bool {
            None
        } else if v.is_none() {
            None
        } else {
            v.try_iter()
                .ok()
                .map(|it| it.filter_map(|x| x.ok()?.extract::<String>().ok()).collect())
        }
    });

    for m in msgs {
        let mbound = m.bind(py);
        let mb = mbound.cast::<BaseMessage>()?;
        let b = mb.borrow();
        if let Some(names) = &exclude_names {
            if b.name.as_ref().map(|n| names.contains(n)).unwrap_or(false) {
                continue;
            }
        }
        if let Some(types) = &exclude_types {
            if matches_message_types(py, mbound, types)? {
                continue;
            }
        }
        if let Some(ids) = &exclude_ids {
            if b.id.as_ref().map(|i| ids.contains(i)).unwrap_or(false) {
                continue;
            }
        }
        if excl_tc_bool
            && ((b.kind == "ai" && !b.tool_calls.bind(py).is_empty())
                || b.kind == "tool")
        {
            continue;
        }
        let new_msg;
        if let Some(set) = &excl_tc_set {
            if b.kind == "ai" && !b.tool_calls.bind(py).is_empty() {
                let filtered_calls = PyList::empty(py);
                for tc in b.tool_calls.bind(py).iter() {
                    let id = tc
                        .cast::<PyDict>()
                        .ok()
                        .and_then(|d| d.get_item("id").ok().flatten())
                        .and_then(|v| v.extract::<String>().ok());
                    if !id.map(|i| set.contains(&i)).unwrap_or(false) {
                        filtered_calls.append(tc)?;
                    }
                }
                if filtered_calls.is_empty() {
                    continue;
                }
                let mut d = b.to_pydict(py)?;
                d.set_item("tool_calls", filtered_calls)?;
                new_msg = mb
                    .get_type()
                    .call((), Some(&d))?
                    .unbind();
            } else if b.kind == "tool"
                && b
                    .tool_call_id
                    .as_ref()
                    .map(|i| set.contains(i))
                    .unwrap_or(false)
            {
                continue;
            } else {
                new_msg = mbound.clone().unbind();
            }
        } else {
            new_msg = mbound.clone().unbind();
        }
        // inclusion criteria
        let has_include = include_names.is_some() || include_types.is_some() || include_ids.is_some();
        if has_include {
            let nb = new_msg.bind(py);
            let nm = nb.cast::<BaseMessage>()?;
            let n = nm.borrow();
            let mut included = false;
            if let Some(names) = &include_names {
                if n.name.as_ref().map(|nm| names.contains(nm)).unwrap_or(false) {
                    included = true;
                }
            }
            if !included {
                if let Some(types) = &include_types {
                    if matches_message_types(py, nb, types)? {
                        included = true;
                    }
                }
            }
            if !included {
                if let Some(ids) = &include_ids {
                    if n.id.as_ref().map(|i| ids.contains(i)).unwrap_or(false) {
                        included = true;
                    }
                }
            }
            if !included {
                continue;
            }
        }
        out.append(new_msg)?;
    }
    Ok(out.unbind().into_any())
}

fn matches_message_types(
    py: Python<'_>,
    msg: &Bound<'_, PyAny>,
    types: &[Py<PyAny>],
) -> PyResult<bool> {
    for t in types {
        let tb = t.bind(py);
        if let Ok(s) = tb.cast::<PyString>() {
            let s = s.to_str()?;
            let msg_type = msg.getattr("type")?.extract::<String>()?;
            if msg_type == s {
                return Ok(true);
            }
            // Also allow matching base kind names (e.g., "human" matches HumanMessageChunk)
            let mb = msg.cast::<BaseMessage>()?;
            if mb.borrow().kind == s {
                return Ok(true);
            }
        } else {
            let builtins = py.import("builtins")?;
            if builtins.call_method1("isinstance", (msg, tb))?.is_truthy()? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub fn convert_to_messages_bound(
    py: Python<'_>,
    input: &Bound<'_, PyAny>,
) -> PyResult<Vec<Py<PyAny>>> {
    // PromptValue has to_messages
    if input.hasattr("to_messages")? {
        let res = input.call_method0("to_messages")?;
        if !res.is_instance_of::<PyList>() && !res.is_instance_of::<PyTuple>() {
            return Err(PyTypeError::new_err("to_messages must return a sequence"));
        }
        let mut out = Vec::new();
        for m in res.try_iter()? {
            let m = m?;
            if m.is_instance_of::<BaseMessage>() {
                out.push(m.unbind());
            } else {
                out.push(convert_one_message(py, &m)?);
            }
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    if input.is_instance_of::<BaseMessage>() {
        out.push(input.clone().unbind());
        return Ok(out);
    }
    if let Ok(d) = input.cast::<PyDict>() {
        out.push(convert_one_message(py, d.as_any())?);
        return Ok(out);
    }
    for item in input.try_iter()? {
        let item = item?;
        let m = convert_one_message(py, &item)?;
        out.push(m);
    }
    Ok(out)
}

#[pyfunction]
pub fn convert_to_messages(py: Python<'_>, messages: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let msgs = convert_to_messages_bound(py, messages)?;
    let out = PyList::new(py, msgs)?;
    Ok(out.unbind().into_any())
}

#[pyfunction]
pub fn messages_from_dict(py: Python<'_>, messages: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let out = PyList::empty(py);
    for item in messages.try_iter()? {
        let item = item?;
        let d = item.cast::<PyDict>()?;
        let msg_type = d
            .get_item("type")?
            .ok_or_else(|| PyKeyError::new_err("type"))?
            .extract::<String>()?;
        let data = d
            .get_item("data")?
            .ok_or_else(|| PyKeyError::new_err("data"))?;
        let data_dict = data.cast::<PyDict>()?;
        let mut kw = data_dict.copy()?;
        let content = kw.get_item("content")?.unwrap_or_else(|| PyString::new(py, "").into_any());
        let kw = if msg_type == "remove" {
            q_dict_remove_ids(py, &kw)?
        } else {
            kw
        };
        if msg_type != "remove" && !kw.contains("id")? {
            kw.set_item("id", py.None())?;
        }
        let content_obj = if msg_type == "remove" { None } else { Some(content) };
        if msg_type == "remove" {
            kw.del_item("content").ok();
        }
        let m = create_message_by_type(py, &msg_type, content_obj.as_ref(), Some(&kw))?;
        out.append(m)?;
    }
    Ok(out.unbind().into_any())
}

fn q_dict_remove_ids<'py>(_py: Python<'py>, d: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    Ok(d.copy()?)
}

#[pyfunction]
pub fn message_chunk_to_message(py: Python<'_>, chunk: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let mb = chunk
        .cast::<BaseMessage>()
        .map_err(|_| PyTypeError::new_err("expected a BaseMessage"))?;
    let b = mb.borrow();
    if !b.is_chunk {
        return Ok(chunk.clone().unbind());
    }
    let kind = b.kind.clone();
    let mut d = b.to_pydict(py)?;
    d.del_item("type").ok();
    if kind == "ai" {
        d.del_item("tool_call_chunks").ok();
        d.del_item("chunk_position").ok();
    }
    let cls_name = match kind.as_str() {
        "human" => "HumanMessage",
        "ai" => "AIMessage",
        "system" => "SystemMessage",
        "chat" => "ChatMessage",
        "tool" => "ToolMessage",
        "function" => "FunctionMessage",
        _ => "BaseMessage",
    };
    let modu = py.import("fast_langchain.messages")?;
    let cls = modu.getattr(cls_name)?;
    Ok(cls.call((), Some(&d))?.unbind())
}

#[pyfunction]
pub fn message_chunk_to_message_type(py: Python<'_>, chunk: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    message_chunk_to_message(py, chunk)
}

#[pyfunction]
#[pyo3(signature = (a, b))]
pub fn messages_equal_ignoring_ids(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let ma = a.cast::<BaseMessage>()?;
    let mb = b.cast::<BaseMessage>()?;
    let ba = ma.borrow();
    let bb = mb.borrow();
    if ba.id != bb.id {
        let same_id = ba.id == bb.id;
        let _ = same_id;
        // compare everything except id
        let mut x = ba.clone_ref_all(py);
        let mut y = bb.clone_ref_all(py);
        x.id = None;
        y.id = None;
        return messages_eq(&x, &y, py);
    }
    messages_eq(&ba, &bb, py)
}

#[pyfunction]
#[pyo3(signature = (messages, *, chunk_separator="\n"))]
pub fn merge_message_runs(
    py: Python<'_>,
    messages: &Bound<'_, PyAny>,
    chunk_separator: &str,
) -> PyResult<Py<PyAny>> {
    let msgs = convert_to_messages_bound(py, messages)?;
    if msgs.is_empty() {
        return Ok(PyList::empty(py).unbind().into_any());
    }
    let mut merged: Vec<Py<PyAny>> = Vec::new();
    for msg in msgs {
        let popped = merged.pop();
        if popped.is_none() {
            merged.push(msg);
            continue;
        }
        let last = popped.unwrap();
        let msg_b = msg.bind(py);
        let last_b = last.bind(py);
        let m_kind = msg_b.cast::<BaseMessage>()?.borrow().kind.clone();
        let l_kind = last_b.cast::<BaseMessage>()?.borrow().kind.clone();
        let same_class = msg_b.get_type().is(last_b.get_type());
        if m_kind == "tool" || !same_class {
            merged.push(last);
            merged.push(msg);
            continue;
        }
        // merge content with chunk_separator
        let m = msg_b.cast::<BaseMessage>()?;
        let l = last_b.cast::<BaseMessage>()?;
        let mb = m.borrow();
        let lb = l.borrow();
        let lc = lb.content.bind(py);
        let mc = mb.content.bind(py);
        let (merged_content, merged_tool_calls, merged_invalid) = if let (Ok(ls), Ok(ms)) =
            (lc.cast::<PyString>(), mc.cast::<PyString>())
        {
            let s = if ls.to_str()?.is_empty() {
                ms.to_str()?.to_string()
            } else if ms.to_str()?.is_empty() {
                ls.to_str()?.to_string()
            } else {
                format!("{}{}{}", ls.to_str()?, chunk_separator, ms.to_str()?)
            };
            (
                PyString::new(py, &s).into_any().unbind(),
                merge_py_value(lb.tool_calls.bind(py), mb.tool_calls.bind(py))?.unbind(),
                merge_py_value(
                    lb.invalid_tool_calls.bind(py),
                    mb.invalid_tool_calls.bind(py),
                )?
                .unbind(),
            )
        } else {
            let merged = merge_content(lc, mc)?;
            (
                merged.unbind(),
                merge_py_value(lb.tool_calls.bind(py), mb.tool_calls.bind(py))?.unbind(),
                merge_py_value(
                    lb.invalid_tool_calls.bind(py),
                    mb.invalid_tool_calls.bind(py),
                )?
                .unbind(),
            )
        };
        let add = merge_py_dicts(lb.additional_kwargs.bind(py), mb.additional_kwargs.bind(py))?;
        let meta = merge_py_dicts(lb.response_metadata.bind(py), mb.response_metadata.bind(py))?;
        let mut kwargs = PyDict::new(py);
        kwargs.set_item("content", merged_content)?;
        kwargs.set_item("additional_kwargs", add)?;
        kwargs.set_item("response_metadata", meta)?;
        if let Some(id) = lb.id.clone() {
            kwargs.set_item("id", id)?;
        }
        if let Some(name) = lb.name.clone() {
            kwargs.set_item("name", name)?;
        }
        if l_kind == "ai" {
            kwargs.set_item("tool_calls", merged_tool_calls)?;
            kwargs.set_item("invalid_tool_calls", merged_invalid)?;
        }
        if l_kind == "chat" {
            kwargs.set_item("role", lb.role.clone().unwrap_or_default())?;
        }
        let new_obj = last_b.get_type().call((), Some(&kwargs))?;
        merged.push(new_obj.unbind());
    }
    Ok(PyList::new(py, merged)?.unbind().into_any())
}

fn not_implemented() -> PyErr {
    pyo3::exceptions::PyNotImplementedError::new_err(
        "Message as a sequence must be (role string, template)",
    )
}

#[pyfunction]
#[pyo3(signature = (messages, max_tokens, token_counter, *, strategy="last", allow_partial=false, end_on=None, start_on=None, include_system=false, text_splitter=None))]
pub fn trim_messages(
    py: Python<'_>,
    messages: &Bound<'_, PyAny>,
    max_tokens: i64,
    token_counter: &Bound<'_, PyAny>,
    strategy: &str,
    allow_partial: bool,
    end_on: Option<&Bound<'_, PyAny>>,
    start_on: Option<&Bound<'_, PyAny>>,
    include_system: bool,
    text_splitter: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let _ = text_splitter;
    if strategy != "first" && strategy != "last" {
        return Err(PyValueError::new_err(format!(
            "Invalid strategy: {strategy}. Must be 'first' or 'last'"
        )));
    }
    let msgs = convert_to_messages_bound(py, messages)?;
    if msgs.is_empty() {
        return Ok(PyList::empty(py).unbind().into_any());
    }
    let approx_tokens = |py: Python<'_>, py_list: &Bound<'_, PyList>| -> PyResult<i64> {
        let mut total = 0i64;
        for m in py_list.iter() {
            if let Ok(mb) = m.cast::<BaseMessage>() {
                let b = mb.borrow();
                let text = b.text_content(py)?;
                total += (text.chars().count() as i64 + 3) / 4 + 3;
            } else {
                let text = m.str()?.to_string_lossy().to_string();
                total += (text.chars().count() as i64 + 3) / 4 + 3;
            }
        }
        Ok(total)
    };
    let count_messages = |py: Python<'_>, list: &[Py<PyAny>]| -> PyResult<i64> {
        let py_list = PyList::new(py, list.iter().map(|m| m.clone_ref(py)))?;
        if let Ok(s) = token_counter.cast::<PyString>() {
            if s.to_str()? == "approximate" {
                return approx_tokens(py, &py_list);
            }
        }
        // try calling token_counter(messages)
        let res = token_counter.call1((py_list.clone(),))?;
        if let Ok(n) = res.extract::<i64>() {
            return Ok(n);
        }
        // fallback: call per message
        let mut total = 0i64;
        for m in py_list.iter() {
            let r = token_counter.call1((m,))?;
            total += r.extract::<i64>()?;
        }
        Ok(total)
    };
    let mut system_msg: Option<Py<PyAny>> = None;
    let mut working: Vec<Py<PyAny>> = msgs;
    if strategy == "last" && include_system && !working.is_empty() {
        let first = working[0].bind(py);
        if first.cast::<BaseMessage>()?.borrow().kind == "system" {
            system_msg = Some(working.remove(0));
        }
    }
    // end_on trim for last
    let type_matches = |m: &Py<PyAny>, py: Python<'_>, spec: &Bound<'_, PyAny>| -> PyResult<bool> {
        let types = if spec.is_instance_of::<PyList>() || spec.is_instance_of::<PyTuple>() {
            spec.try_iter()?.map(|x| x.map(|v| v.unbind())).collect::<PyResult<Vec<_>>>()?
        } else {
            vec![spec.clone().unbind()]
        };
        matches_message_types(py, m.bind(py), &types)
    };
    if strategy == "last" {
        if let Some(eo) = end_on {
            if let Some(pos) = working
                .iter()
                .rposition(|m| type_matches(m, py, eo).unwrap_or(false))
            {
                working.truncate(pos + 1);
            }
        }
    }
    let mut kept: Vec<Py<PyAny>> = Vec::new();
    if strategy == "last" {
        let mut total = 0i64;
        for msg in working.into_iter().rev() {
            let one = PyList::new(py, [msg.clone_ref(py)])?;
            let count = match token_counter.cast::<PyString>() {
                Ok(s) if s.to_str()? == "approximate" => approx_tokens(py, &one)?,
                _ => token_counter.call1((one,))?.extract::<i64>()?,
            };
            if total + count > max_tokens && !kept.is_empty() {
                break;
            }
            if total + count > max_tokens && kept.is_empty() {
                if allow_partial {
                    // include truncated text
                } else {
                    // LangChain raises ValueError if single message > max_tokens
                    return Err(PyValueError::new_err(
                        "message(s) exceed max_tokens",
                    ));
                }
            }
            total += count;
            kept.push(msg);
        }
        kept.reverse();
        if let Some(st) = start_on {
            if let Some(pos) = kept
                .iter()
                .position(|m| type_matches(m, py, st).unwrap_or(false))
            {
                kept.drain(..pos);
            }
        }
        if let Some(sys) = system_msg {
            kept.insert(0, sys);
        }
    } else {
        let mut total = 0i64;
        for msg in working.into_iter() {
            let one = PyList::new(py, [msg.clone_ref(py)])?;
            let count = match token_counter.cast::<PyString>() {
                Ok(s) if s.to_str()? == "approximate" => approx_tokens(py, &one)?,
                _ => token_counter.call1((one,))?.extract::<i64>()?,
            };
            if total + count > max_tokens && !kept.is_empty() {
                break;
            }
            total += count;
            kept.push(msg);
        }
        if let Some(eo) = end_on {
            if let Some(pos) = kept
                .iter()
                .rposition(|m| type_matches(m, py, eo).unwrap_or(false))
            {
                kept.truncate(pos + 1);
            }
        }
    }
    let _ = count_messages;
    Ok(PyList::new(py, kept)?.unbind().into_any())
}

#[pyfunction]
#[pyo3(signature = (messages, *, chars_per_token=4.0, **kwargs))]
pub fn count_tokens_approximately(
    py: Python<'_>,
    messages: &Bound<'_, PyAny>,
    chars_per_token: f64,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<i64> {
    let _ = kwargs;
    let msgs = convert_to_messages_bound(py, messages)?;
    let mut total = 0i64;
    for m in msgs {
        let mb = m.bind(py).cast::<BaseMessage>()?;
        let b = mb.borrow();
        let text = b.text_content(py)?;
        total += (text.chars().count() as f64 / chars_per_token.max(0.01)).ceil() as i64 + 3;
        for k in b.tool_calls.bind(py).iter() {
            let s = k.str()?.to_string_lossy().to_string();
            total += (s.chars().count() as f64 / chars_per_token.max(0.01)).ceil() as i64;
        }
        let extra = b.additional_kwargs.bind(py);
        if !extra.is_empty() {
            let s = extra.str()?.to_string_lossy().to_string();
            total += (s.chars().count() as f64 / chars_per_token.max(0.01)).ceil() as i64;
        }
    }
    Ok(total)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<BaseMessage>()?;
    m.add_class::<HumanMessage>()?;
    m.add_class::<AIMessage>()?;
    m.add_class::<SystemMessage>()?;
    m.add_class::<ChatMessage>()?;
    m.add_class::<ToolMessage>()?;
    m.add_class::<FunctionMessage>()?;
    m.add_class::<RemoveMessage>()?;
    m.add_class::<HumanMessageChunk>()?;
    m.add_class::<AIMessageChunk>()?;
    m.add_class::<SystemMessageChunk>()?;
    m.add_class::<ChatMessageChunk>()?;
    m.add_class::<ToolMessageChunk>()?;
    m.add_class::<FunctionMessageChunk>()?;
    m.add_function(wrap_pyfunction!(message_to_dict, m)?)?;
    m.add_function(wrap_pyfunction!(messages_to_dict, m)?)?;
    m.add_function(wrap_pyfunction!(messages_from_dict, m)?)?;
    m.add_function(wrap_pyfunction!(convert_to_messages, m)?)?;
    m.add_function(wrap_pyfunction!(get_buffer_string, m)?)?;
    m.add_function(wrap_pyfunction!(filter_messages, m)?)?;
    m.add_function(wrap_pyfunction!(message_chunk_to_message, m)?)?;
    m.add_function(wrap_pyfunction!(message_chunk_to_message_type, m)?)?;
    m.add_function(wrap_pyfunction!(messages_equal_ignoring_ids, m)?)?;
    m.add_function(wrap_pyfunction!(merge_message_runs, m)?)?;
    m.add_function(wrap_pyfunction!(trim_messages, m)?)?;
    m.add_function(wrap_pyfunction!(count_tokens_approximately, m)?)?;
    py.run(
        c"",
        None,
        None,
    )?;
    Ok(())
}
