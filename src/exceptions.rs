use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;

create_exception!(fast_langchain, OutputParserException, PyValueError);
create_exception!(fast_langchain, LangChainException, PyException);
create_exception!(fast_langchain, TracerException, PyException);
create_exception!(fast_langchain, ContextOverflowError, PyException);

pub fn message_coercion_error(py: Python<'_>, message: &str) -> PyErr {
    let _ = py;
    PyValueError::new_err(message.to_string())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("OutputParserException", py.get_type::<OutputParserException>())?;
    m.add("LangChainException", py.get_type::<LangChainException>())?;
    m.add("TracerException", py.get_type::<TracerException>())?;
    m.add("ContextOverflowError", py.get_type::<ContextOverflowError>())?;
    Ok(())
}
