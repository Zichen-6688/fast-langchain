use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyString, PyStringMethods};

use crate::util::{auto_id, dict_or_empty, extract_str_opt, kw_get, opt_to_py, py_eq};

#[pyclass(subclass, module = "fast_langchain.documents")]
pub struct Document {
    #[pyo3(get, set)]
    pub page_content: Py<PyAny>,
    pub metadata: Py<PyDict>,
    pub id: Option<String>,
    pub extra: Py<PyDict>,
}

#[pymethods]
impl Document {
    #[new]
    #[pyo3(signature = (page_content=None, *, metadata=None, id=None, **kwargs))]
    fn new(
        py: Python<'_>,
        page_content: Option<&Bound<'_, PyAny>>,
        metadata: Option<&Bound<'_, PyAny>>,
        id: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let page_content = match page_content {
            Some(c) => c.clone().unbind(),
            None => PyString::new(py, "").into_any().unbind(),
        };
        let metadata = dict_or_empty(py, metadata)?;
        let id = extract_str_opt(id, "id")?;
        let extra = match kwargs {
            Some(d) => d.copy()?.unbind(),
            None => PyDict::new(py).unbind(),
        };
        Ok(Document {
            page_content,
            metadata,
            id,
            extra,
        })
    }

    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.metadata.bind(py).clone()
    }

    #[setter]
    fn set_metadata(&mut self, value: Py<PyDict>) {
        self.metadata = value;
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
    fn text<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let modu = py.import("fast_langchain.messages")?;
        let cls = modu.getattr("TextAccessor")?;
        let s = if let Ok(s) = self.page_content.bind(py).cast::<PyString>() {
            s.to_str()?.to_string()
        } else {
            self.page_content.bind(py).str()?.to_str()?.to_string()
        };
        cls.call1((s,))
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
            return Ok(slf.get_type().call((), Some(kwargs))?.unbind());
        }
        Ok(slf.get_type().call((), Some(&d))?.unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let pc = self.page_content.bind(py).repr()?.to_string_lossy().to_string();
        let md = self.metadata.bind(py).repr()?.to_string_lossy().to_string();
        let id = opt_to_py(py, self.id.clone());
        let ids = id.bind(py).repr()?.to_string_lossy().to_string();
        Ok(format!("Document(id={ids}, metadata={md}, page_content={pc})"))
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        match op {
            CompareOp::Eq | CompareOp::Ne => {
                let eq = self.eq_impl(py, other)?;
                let res = if matches!(op, CompareOp::Eq) { eq } else { !eq };
                Ok(pyo3::types::PyBool::new(py, res).to_owned().into_any().unbind())
            }
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(v) = self.extra.bind(py).get_item(name)? {
            return Ok(v.unbind());
        }
        Err(pyo3::exceptions::PyAttributeError::new_err(format!(
            "Document has no attribute '{name}'"
        )))
    }

    #[classmethod]
    fn is_lc_serializable(cls: &Bound<'_, pyo3::types::PyType>) -> bool {
        let _ = cls;
        true
    }

    #[classmethod]
    fn get_lc_namespace(cls: &Bound<'_, pyo3::types::PyType>) -> Vec<String> {
        let _ = cls;
        vec![
            "langchain".to_string(),
            "schema".to_string(),
            "document".to_string(),
        ]
    }

    fn to_json<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lc", 1)?;
        out.set_item("type", "constructor")?;
        out.set_item(
            "id",
            pyo3::types::PyList::new(
                py,
                ["langchain", "schema", "document", "Document"],
            )?,
        )?;
        out.set_item("kwargs", self.to_pydict(py)?)?;
        Ok(out)
    }
}

impl Document {
    fn eq_impl(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.cast::<Document>() else {
            return Ok(false);
        };
        let o = other.borrow();
        if !py_eq(self.page_content.bind(py), o.page_content.bind(py))? {
            return Ok(false);
        }
        if !py_eq(self.metadata.bind(py), o.metadata.bind(py))? {
            return Ok(false);
        }
        if self.id != o.id {
            return Ok(false);
        }
        Ok(true)
    }

    pub fn to_pydict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("id", opt_to_py(py, self.id.clone()))?;
        d.set_item("metadata", self.metadata.bind(py).copy()?)?;
        d.set_item("page_content", self.page_content.bind(py))?;
        d.set_item("type", "Document")?;
        for (k, v) in self.extra.bind(py).iter() {
            d.set_item(k, v)?;
        }
        Ok(d)
    }
}

#[pyfunction]
pub fn create_document(
    py: Python<'_>,
    page_content: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    id: Option<&Bound<'_, PyAny>>,
) -> PyResult<Document> {
    Document::new(py, page_content, metadata, id, None)
}

#[pyfunction]
pub fn document_to_py_dict(py: Python<'_>, doc: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let d = doc
        .cast::<Document>()
        .map_err(|_| PyTypeError::new_err("expected Document"))?;
    Ok(d.borrow().to_pydict(py)?.unbind().into_any())
}

pub fn document_page_content(py: Python<'_>, doc: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(d) = doc.cast::<Document>() {
        let b = d.borrow();
        let c = b.page_content.bind(py);
        if let Ok(s) = c.cast::<PyString>() {
            return Ok(s.to_str()?.to_string());
        }
        return Ok(c.str()?.to_str()?.to_string());
    }
    if let Ok(s) = doc.getattr("page_content")?.cast::<PyString>() {
        return Ok(s.to_str()?.to_string());
    }
    if let Ok(s) = doc.getattr("page_content")?.str()?.cast::<PyString>() {
        return Ok(s.to_str()?.to_string());
    }
    Err(PyTypeError::new_err("expected Document"))
}

pub fn document_metadata<'py>(
    py: Python<'py>,
    doc: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Ok(d) = doc.cast::<Document>() {
        return Ok(d.borrow().metadata.bind(py).clone());
    }
    let md = doc.getattr("metadata")?;
    md.cast::<PyDict>()
        .cloned()
        .map_err(|_| PyTypeError::new_err("document metadata must be a dict"))
}

pub fn document_id(doc: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if let Ok(d) = doc.cast::<Document>() {
        return Ok(d.borrow().id.clone());
    }
    let id = doc.getattr("id")?;
    extract_str_opt(Some(&id), "id")
}

pub fn new_document_with(
    py: Python<'_>,
    page_content: &str,
    metadata: &Bound<'_, PyDict>,
    id: Option<String>,
) -> PyResult<Py<Document>> {
    let d = PyDict::new(py);
    d.set_item("page_content", page_content)?;
    d.set_item("metadata", metadata.copy()?)?;
    if let Some(i) = &id {
        d.set_item("id", i)?;
    }
    Py::new(
        py,
        Document {
            page_content: PyString::new(py, page_content).into_any().unbind(),
            metadata: metadata.copy()?.unbind(),
            id,
            extra: PyDict::new(py).unbind(),
        },
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Document>()?;
    m.add_function(wrap_pyfunction!(create_document, m)?)?;
    m.add_function(wrap_pyfunction!(document_to_py_dict, m)?)?;
    Ok(())
}
