use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyList, PyListMethods, PyString, PyStringMethods};
use uuid::Uuid;

pub fn auto_id() -> String {
    format!("lc_{}", Uuid::new_v4())
}

pub fn is_auto_id(id: &str) -> bool {
    id.starts_with("lc_") && !id.starts_with("lc_run-")
}

pub fn opt_to_py(py: Python<'_>, v: Option<String>) -> Py<PyAny> {
    match v {
        Some(s) => PyString::new(py, &s).into_any().unbind(),
        None => py.None(),
    }
}

pub fn dict_or_empty<'py>(
    py: Python<'py>,
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyDict>> {
    match value {
        None => Ok(PyDict::new(py).unbind()),
        Some(v) if v.is_none() => Ok(PyDict::new(py).unbind()),
        Some(v) => {
            let d = v
                .cast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("expected a dict"))?;
            Ok(d.copy()?.unbind())
        }
    }
}

pub fn list_or_empty<'py>(
    py: Python<'py>,
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyList>> {
    match value {
        None => Ok(PyList::empty(py).unbind()),
        Some(v) if v.is_none() => Ok(PyList::empty(py).unbind()),
        Some(v) => {
            let l = v
                .cast::<PyList>()
                .map_err(|_| PyTypeError::new_err("expected a list"))?;
            Ok(PyList::new(py, l.iter())?.unbind())
        }
    }
}

pub fn opt_any_or_none(py: Python<'_>, value: Option<&Bound<'_, PyAny>>) -> Py<PyAny> {
    match value {
        None => py.None(),
        Some(v) => v.clone().unbind(),
    }
}

pub fn extract_str_opt(obj: Option<&Bound<'_, PyAny>>, what: &str) -> PyResult<Option<String>> {
    match obj {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => {
            if let Ok(s) = v.cast::<PyString>() {
                return Ok(Some(s.to_str()?.to_string()));
            }
            // pydantic coerces numbers to str for id, but keep other types strict
            if v.is_instance_of::<pyo3::types::PyInt>() || v.is_instance_of::<pyo3::types::PyFloat>() {
                return Ok(Some(v.str()?.to_str()?.to_string()));
            }
            Err(PyTypeError::new_err(format!("{what} must be a string")))
        }
    }
}

pub fn require_str(obj: Option<&Bound<'_, PyAny>>, what: &str) -> PyResult<String> {
    match obj {
        Some(v) => {
            let s = v
                .cast::<PyString>()
                .map_err(|_| PyTypeError::new_err(format!("{what} must be a string")))?;
            Ok(s.to_str()?.to_string())
        }
        None => Err(PyTypeError::new_err(format!("missing required argument {what}"))),
    }
}

pub fn kw_get<'py>(
    kwargs: Option<&Bound<'py, PyDict>>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match kwargs {
        None => Ok(None),
        Some(d) => d.get_item(key),
    }
}

pub fn py_eq(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(a.rich_compare(b, pyo3::basic::CompareOp::Eq)?.is_truthy()?)
}

pub fn py_obj_eq(a: &Py<PyAny>, b: &Py<PyAny>, py: Python<'_>) -> PyResult<bool> {
    py_eq(a.bind(py), b.bind(py))
}

pub fn new_list(py: Python<'_>) -> Py<PyList> {
    PyList::empty(py).unbind()
}

pub fn none_or_instance<'a, 'py>(
    py: Python<'py>,
    obj: &'a Bound<'py, PyAny>,
    cls: &Bound<'py, PyAny>,
) -> bool {
    py.eval(
        c"lambda o, c: isinstance(o, c)",
        None,
        None,
    )
    .and_then(|f| f.call1((obj, cls)))
    .and_then(|r| r.is_truthy())
    .unwrap_or(false)
}

pub fn is_instance_of_any(obj: &Bound<'_, PyAny>, module: &str, name: &str) -> bool {
    let py = obj.py();
    let Ok(sys) = py.import("sys") else {
        return false;
    };
    let Ok(modules) = sys.getattr("modules") else {
        return false;
    };
    let Ok(m) = modules.get_item(module) else {
        return false;
    };
    let Ok(cls) = m.getattr(name) else {
        return false;
    };
    obj.is_instance(&cls).unwrap_or(false)
}

pub fn value_error(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}
