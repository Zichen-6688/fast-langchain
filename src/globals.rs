use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use pyo3::prelude::*;

static DEBUG: AtomicBool = AtomicBool::new(false);
static VERBOSE: AtomicBool = AtomicBool::new(false);
static LLM_CACHE: OnceLock<Mutex<Option<Py<PyAny>>>> = OnceLock::new();

fn cache_slot() -> &'static Mutex<Option<Py<PyAny>>> {
    LLM_CACHE.get_or_init(|| Mutex::new(None))
}

#[pyfunction]
pub fn get_debug() -> bool {
    DEBUG.load(Ordering::Relaxed)
}

#[pyfunction]
pub fn set_debug(value: bool) {
    DEBUG.store(value, Ordering::Relaxed);
}

#[pyfunction]
pub fn get_verbose() -> bool {
    VERBOSE.load(Ordering::Relaxed)
}

#[pyfunction]
pub fn set_verbose(value: bool) {
    VERBOSE.store(value, Ordering::Relaxed);
}

#[pyfunction]
pub fn get_llm_cache(py: Python<'_>) -> Option<Py<PyAny>> {
    let guard = cache_slot().lock().unwrap();
    guard.as_ref().map(|c| c.clone_ref(py))
}

#[pyfunction]
pub fn set_llm_cache(py: Python<'_>, value: Option<Py<PyAny>>) {
    let mut guard = cache_slot().lock().unwrap();
    *guard = value.map(|v| v.clone_ref(py));
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(get_debug, m)?)?;
    m.add_function(wrap_pyfunction!(set_debug, m)?)?;
    m.add_function(wrap_pyfunction!(get_verbose, m)?)?;
    m.add_function(wrap_pyfunction!(set_verbose, m)?)?;
    m.add_function(wrap_pyfunction!(get_llm_cache, m)?)?;
    m.add_function(wrap_pyfunction!(set_llm_cache, m)?)?;
    Ok(())
}
