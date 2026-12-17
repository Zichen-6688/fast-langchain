use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyString, PyStringMethods, PyTuple};

use crate::messages::{convert_to_messages_bound, get_buffer_string};

#[pyclass(subclass, module = "fast_langchain.prompt_values")]
pub struct PromptValue {}

#[pyclass(extends = PromptValue, module = "fast_langchain.prompt_values")]
pub struct StringPromptValue {
    pub text: String,
}

#[pyclass(extends = PromptValue, module = "fast_langchain.prompt_values")]
pub struct ChatPromptValue {
    pub messages: Py<PyList>,
}

#[pymethods]
impl PromptValue {
    #[new]
    fn new() -> Self {
        PromptValue {}
    }
}

#[pymethods]
impl StringPromptValue {
    #[new]
    fn new(text: String) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PromptValue {}).add_subclass(StringPromptValue { text })
    }

    #[getter]
    fn text(&self) -> String {
        self.text.clone()
    }

    #[setter]
    fn set_text(&mut self, value: String) {
        self.text = value;
    }

    #[getter(r#type)]
    fn get_type(&self) -> String {
        "StringPromptValue".to_string()
    }

    fn to_string(&self) -> String {
        self.text.clone()
    }

    fn to_messages(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cls = py.import("fast_langchain.messages")?.getattr("HumanMessage")?;
        let m = cls.call1((self.text.as_str(),))?;
        Ok(PyList::new(py, [m])?.unbind().into_any())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let t = PyString::new(py, &self.text).repr()?.to_string_lossy().to_string();
        Ok(format!("StringPromptValue(text={t})"))
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(o) = other.cast::<StringPromptValue>() {
            Ok(self.text == o.borrow().text)
        } else if let Ok(o) = other.cast::<ChatPromptValue>() {
            let ob = o.borrow();
            let msgs = ob.messages.bind(py);
            Ok(msgs.len() == 1
                && msgs
                    .get_item(0)
                    .ok()
                    .and_then(|m| m.getattr("content").ok())
                    .and_then(|c| c.extract::<String>().ok())
                    .map(|s| s == self.text)
                    .unwrap_or(false))
        } else {
            Ok(false)
        }
    }
}

#[pymethods]
impl ChatPromptValue {
    #[new]
    #[pyo3(signature = (messages))]
    fn new(messages: &Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let py = messages.py();
        let list = PyList::empty(py);
        if messages.is_instance_of::<PyString>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "messages must be a sequence of BaseMessage",
            ));
        }
        for m in messages.try_iter()? {
            list.append(m?)?;
        }
        Ok(PyClassInitializer::from(PromptValue {}).add_subclass(ChatPromptValue {
            messages: list.unbind(),
        }))
    }

    #[getter]
    fn messages<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.messages.bind(py).clone()
    }

    #[setter]
    fn set_messages(&mut self, value: Py<PyList>) {
        self.messages = value;
    }

    #[getter(r#type)]
    fn get_type(&self) -> String {
        "ChatPromptValueConcrete".to_string()
    }

    fn to_string(&self, py: Python<'_>) -> PyResult<String> {
        get_buffer_string(
            py,
            self.messages.bind(py).as_any(),
            "Human",
            "AI",
            "System",
            "Function",
            "Tool",
            "\n",
            "prefix",
        )
    }

    fn to_messages(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = PyList::empty(py);
        for m in self.messages.bind(py).iter() {
            let converted = if m.is_instance_of::<crate::messages::BaseMessage>() {
                m.clone().unbind()
            } else {
                crate::messages::convert_one_message(py, &m)?
            };
            out.append(converted)?;
        }
        Ok(out.unbind().into_any())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let ms = self.messages.bind(py).repr()?.to_string_lossy().to_string();
        Ok(format!("ChatPromptValue(messages={ms})"))
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<ChatPromptValue>() else {
            return Ok(false);
        };
        let a = self.messages.bind(py);
        let ob = o.borrow();
        let b = ob.messages.bind(py);
        if a.len() != b.len() {
            return Ok(false);
        }
        for i in 0..a.len() {
            if !crate::util::py_eq(&a.get_item(i)?, &b.get_item(i)?)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[pyclass(extends = PromptValue, module = "fast_langchain.prompt_values")]
pub struct ImagePromptValue {
    pub image_url: Py<PyAny>,
}

#[pymethods]
impl ImagePromptValue {
    #[new]
    fn new(image_url: Py<PyAny>) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PromptValue {}).add_subclass(ImagePromptValue { image_url })
    }

    #[getter]
    fn image_url(&self, py: Python<'_>) -> Py<PyAny> {
        self.image_url.clone_ref(py)
    }

    #[getter(r#type)]
    fn get_type(&self) -> String {
        "ImagePromptValue".to_string()
    }

    fn to_string(&self, py: Python<'_>) -> PyResult<String> {
        let u = self.image_url.bind(py);
        if let Ok(d) = u.cast::<PyDict>() {
            if let Some(inner) = d.get_item("image_url")? {
                if let Ok(dd) = inner.cast::<PyDict>() {
                    if let Some(url) = dd.get_item("url")? {
                        if let Ok(s) = url.extract::<String>() {
                            return Ok(s);
                        }
                    }
                }
            }
        }
        if let Ok(s) = u.extract::<String>() {
            return Ok(s);
        }
        Ok(u.str()?.to_string_lossy().to_string())
    }

    fn to_messages(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cls = py.import("fast_langchain.messages")?.getattr("HumanMessage")?;
        let blocks = PyList::empty(py);
        let d = PyDict::new(py);
        d.set_item("type", "image_url")?;
        d.set_item("image_url", self.image_url.bind(py))?;
        blocks.append(d)?;
        let m = cls.call1((blocks,))?;
        Ok(PyList::new(py, [m])?.unbind().into_any())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let _ = PyTuple::empty(py);
        Ok(format!("ImagePromptValue(image_url={})", self.image_url.bind(py).repr()?))
    }
}

pub fn prompt_value_to_messages(py: Python<'_>, input: &Bound<'_, PyAny>) -> Option<Vec<Py<PyAny>>> {
    let _ = (py, input);
    None
}

pub fn is_prompt_value(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PromptValue>()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PromptValue>()?;
    m.add_class::<StringPromptValue>()?;
    m.add_class::<ChatPromptValue>()?;
    m.add_class::<ImagePromptValue>()?;
    let _ = convert_to_messages_bound;
    Ok(())
}
