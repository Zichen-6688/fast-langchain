use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyStopAsyncIteration, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyAnyMethods, PyBool, PyDict, PyDictMethods, PyList, PyListMethods, PyString, PyStringMethods,
    PyTuple, PyTupleMethods, PyType,
};
use pyo3::{IntoPyObjectExt, PyClassInitializer};

use crate::util::{dict_or_empty, extract_str_opt, kw_get, py_eq};

// ---------------------------------------------------------------------------
// Async helpers
// ---------------------------------------------------------------------------

pub fn ready_future<'py>(py: Python<'py>, value: Py<PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("fast_langchain.runnables")?
        .getattr("_ready")?
        .call1((value,))
}

pub fn ready_err_future<'py>(py: Python<'py>, err: PyErr) -> PyResult<Bound<'py, PyAny>> {
    let exc = err.value(py);
    py.import("fast_langchain.runnables")?
        .getattr("_error")?
        .call1((exc,))
}

fn loop_running(py: Python<'_>) -> bool {
    py.import("asyncio")
        .and_then(|m| m.call_method0("get_running_loop"))
        .is_ok()
}

fn defer_method<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    args: &Bound<'py, PyAny>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let helper = py.import("fast_langchain.runnables")?.getattr("_defer_method")?;
    let mut kw = PyDict::new(py);
    kw.set_item("name", name)?;
    kw.set_item("args", args)?;
    if let Some(d) = kwargs {
        kw.set_item("kwargs", d)?;
    } else {
        kw.set_item("kwargs", py.None())?;
    }
    helper.call((obj,), Some(&kw))
}

pub fn await_python_awaitable<'py>(
    py: Python<'py>,
    awaitable: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
    let fut = pyo3_async_runtimes::tokio::into_future(awaitable)?;
    let fut = pyo3_async_runtimes::tokio::scope(locals.clone(), async move { fut.await });
    pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals, fut)
}

fn is_awaitable(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    py.import("inspect")
        .and_then(|m| m.call_method1("isawaitable", (obj,)))
        .and_then(|b| b.is_truthy())
        .unwrap_or(false)
}

fn run_awaitable_sync(py: Python<'_>, awaitable: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let asyncio = py.import("asyncio")?;
    if asyncio.call_method0("get_running_loop").is_ok() {
        return Err(PyRuntimeError::new_err(
            "Cannot run an async function synchronously while an event loop is running. Use ainvoke instead.",
        ));
    }
    Ok(asyncio.call_method1("run", (awaitable,))?.unbind())
}

fn signature_has_config(py: Python<'_>, func: &Bound<'_, PyAny>) -> bool {
    let Ok(inspect) = py.import("inspect") else {
        return false;
    };
    let Ok(sig) = inspect.call_method1("signature", (func,)) else {
        return false;
    };
    let Ok(params) = sig.getattr("parameters") else {
        return false;
    };
    params.contains("config").unwrap_or(false)
}

fn is_coroutine_function(py: Python<'_>, func: &Bound<'_, PyAny>) -> bool {
    let Ok(inspect) = py.import("inspect") else {
        return false;
    };
    let a = inspect
        .call_method1("iscoroutinefunction", (func,))
        .and_then(|b| b.is_truthy())
        .unwrap_or(false);
    let b = inspect
        .call_method1("isasyncgenfunction", (func,))
        .and_then(|b| b.is_truthy())
        .unwrap_or(false);
    a || b
}

// ---------------------------------------------------------------------------
// Runnable core
// ---------------------------------------------------------------------------

#[pyclass(subclass, module = "fast_langchain.runnables")]
pub struct Runnable {
    pub kind: String,
    pub func: Py<PyAny>,
    pub afunc: Py<PyAny>,
    pub steps: Py<PyAny>,
    pub keys: Py<PyAny>,
    pub default: Py<PyAny>,
    pub primary: Py<PyAny>,
    pub config: Py<PyDict>,
    pub bound: Py<PyDict>,
    pub name: Option<String>,
    pub accepts_config: bool,
    pub accepts_afunc_config: bool,
    pub fallbacks: Py<PyAny>,
    pub exceptions: Py<PyAny>,
    pub exception_key: Option<String>,
    pub retry_attempts: usize,
    pub retry_wait_ms: f64,
    pub retry_exponential: bool,
    pub retry_on: Py<PyAny>,
    pub extra: Py<PyDict>,
}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableLambda {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableSequence {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableParallel {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnablePassthrough {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableAssign {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnablePick {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableBranch {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableWithFallbacks {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableBinding {}

#[pyclass(extends = Runnable, module = "fast_langchain.runnables")]
pub struct RunnableGenerator {}

fn empty_runnable(py: Python<'_>, kind: &str) -> Runnable {
    Runnable {
        kind: kind.to_string(),
        func: py.None(),
        afunc: py.None(),
        steps: py.None(),
        keys: py.None(),
        default: py.None(),
        primary: py.None(),
        config: PyDict::new(py).unbind(),
        bound: PyDict::new(py).unbind(),
        name: None,
        accepts_config: false,
        accepts_afunc_config: false,
        fallbacks: py.None(),
        exceptions: py.None(),
        exception_key: None,
        retry_attempts: 1,
        retry_wait_ms: 0.0,
        retry_exponential: false,
        retry_on: py.None(),
        extra: PyDict::new(py).unbind(),
    }
}

pub fn coerce_to_runnable(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if obj.is_none() {
        return Err(PyTypeError::new_err("Cannot coerce None to a Runnable"));
    }
    if obj.is_instance_of::<Runnable>() {
        return Ok(obj.clone().unbind());
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return new_parallel_from_dict(py, d);
    }
    if obj.hasattr("invoke")? {
        return Ok(obj.clone().unbind());
    }
    if obj.is_callable() || obj.hasattr("__call__")? {
        let f = obj.clone().unbind();
        return new_lambda(py, f, None, None);
    }
    Err(PyTypeError::new_err(format!(
        "{} is not a Runnable or a callable.",
        obj.repr()?
    )))
}

pub fn new_lambda(
    py: Python<'_>,
    func: Py<PyAny>,
    afunc: Option<Py<PyAny>>,
    name: Option<String>,
) -> PyResult<Py<PyAny>> {
    let mut base = empty_runnable(py, "lambda");
    let func_b = func.bind(py);
    if !func_b.is_callable() && !func_b.hasattr("__call__")? {
        return Err(PyTypeError::new_err(
            "Expected a callable type for `func`.",
        ));
    }
    let is_async = is_coroutine_function(py, func_b);
    if let Some(af) = &afunc {
        if is_async {
            return Err(PyTypeError::new_err(
                "Func was provided as a coroutine function, but afunc was also provided. If providing both, func should be a regular function to avoid ambiguity.",
            ));
        }
        base.func = func;
        base.afunc = af.clone_ref(py);
        base.accepts_config = signature_has_config(py, base.func.bind(py));
        base.accepts_afunc_config = signature_has_config(py, base.afunc.bind(py));
        base.name = name;
    } else if is_async {
        base.afunc = func.clone_ref(py);
        base.accepts_afunc_config = signature_has_config(py, base.afunc.bind(py));
        base.name = name.or_else(|| {
            func_b
                .getattr("__name__")
                .ok()
                .and_then(|n| n.extract::<String>().ok())
                .filter(|n| n != "<lambda>")
        });
    } else {
        base.accepts_config = signature_has_config(py, func_b);
        base.name = name.or_else(|| {
            func_b
                .getattr("__name__")
                .ok()
                .and_then(|n| n.extract::<String>().ok())
                .filter(|n| n != "<lambda>")
        });
        base.func = func;
    }
    let obj = Py::new(
        py,
        PyClassInitializer::from(base).add_subclass(RunnableLambda {}),
    )?;
    Ok(obj.into_any())
}

pub fn new_sequence(py: Python<'_>, steps: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    let mut flat: Vec<Py<PyAny>> = Vec::new();
    for s in steps {
        let coerced = coerce_to_runnable(py, s.bind(py))?;
        let cb = coerced.bind(py);
        if let Ok(r) = cb.cast::<Runnable>() {
            if r.borrow().kind == "sequence" {
                let inner = r.borrow().steps.clone_ref(py);
                if let Ok(list) = inner.bind(py).cast::<PyList>() {
                    for item in list.iter() {
                        flat.push(item.unbind());
                    }
                    continue;
                }
            }
        }
        flat.push(coerced);
    }
    let mut base = empty_runnable(py, "sequence");
    base.steps = PyList::new(py, flat)?.unbind().into_any();
    let obj = Py::new(
        py,
        PyClassInitializer::from(base).add_subclass(RunnableSequence {}),
    )?;
    Ok(obj.into_any())
}

pub fn new_parallel_from_dict(py: Python<'_>, mapping: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (k, v) in mapping.iter() {
        let coerced = coerce_to_runnable(py, &v)?;
        out.set_item(k, coerced)?;
    }
    let mut base = empty_runnable(py, "parallel");
    base.steps = out.unbind().into_any();
    let obj = Py::new(
        py,
        PyClassInitializer::from(base).add_subclass(RunnableParallel {}),
    )?;
    Ok(obj.into_any())
}

fn new_passthrough_kind(
    py: Python<'_>,
    kind: &str,
    steps: Py<PyAny>,
    func: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let mut base = empty_runnable(py, kind);
    base.steps = steps;
    if let Some(f) = func {
        if !f.is_none() {
            base.func = f.clone().unbind();
            base.accepts_config = signature_has_config(py, f);
        }
    }
    let obj = Py::new(
        py,
        PyClassInitializer::from(base).add_subclass(RunnablePassthrough {}),
    )?;
    Ok(obj.into_any())
}

pub fn new_pick(py: Python<'_>, keys: Py<PyAny>) -> PyResult<Py<PyAny>> {
    let mut base = empty_runnable(py, "pick");
    base.keys = keys;
    let obj = Py::new(
        py,
        PyClassInitializer::from(base).add_subclass(RunnablePick {}),
    )?;
    Ok(obj.into_any())
}

// ---------------------------------------------------------------------------
// Core invocation
// ---------------------------------------------------------------------------

pub fn invoke_from(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    input: Py<PyAny>,
    config: Option<&Py<PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(r) = obj.cast::<Runnable>() {
        return invoke_native(py, r, r, input, config, kwargs);
    }
    call_python_invoke(py, obj, input, config, kwargs)
}

fn call_python_invoke(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    input: Py<PyAny>,
    config: Option<&Py<PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if obj.hasattr("invoke")? {
        let kw = match kwargs {
            Some(d) => d.copy()?,
            None => PyDict::new(py),
        };
        if let Some(c) = config {
            kw.set_item("config", c.bind(py))?;
        }
        return Ok(obj
            .call_method("invoke", (input.bind(py),), Some(&kw))?
            .unbind());
    }
    if obj.is_callable() {
        let kw = match kwargs {
            Some(d) => d.copy()?,
            None => PyDict::new(py),
        };
        return Ok(obj.call((input.bind(py),), Some(&kw))?.unbind());
    }
    Err(PyTypeError::new_err(format!(
        "{} is not a Runnable or a callable.",
        obj.repr()?
    )))
}

fn call_python_ainvoke(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    input: Py<PyAny>,
    config: Option<&Py<PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if obj.hasattr("ainvoke")? {
        let kw = match kwargs {
            Some(d) => d.copy()?,
            None => PyDict::new(py),
        };
        if let Some(c) = config {
            kw.set_item("config", c.bind(py))?;
        }
        return Ok(obj
            .call_method("ainvoke", (input.bind(py),), Some(&kw))?
            .unbind());
    }
    let res = invoke_from(py, obj, input, config, kwargs)?;
    Ok(res)
}

fn merge_config_kwargs<'py>(
    py: Python<'py>,
    config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    match config {
        Some(c) if !c.is_none() => Ok(c.clone()),
        _ => Ok(PyDict::new(py).into_any()),
    }
}

fn run_lambda_native(
    py: Python<'_>,
    slf: &Bound<'_, Runnable>,
    input: Py<PyAny>,
    config: Option<&Py<PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let (func, afunc, bound, accepts_config, bound_config) = {
        let b = slf.borrow();
        (
            b.func.clone_ref(py),
            b.afunc.clone_ref(py),
            b.bound.bind(py).copy()?,
            b.accepts_config || b.accepts_afunc_config,
            b.config.bind(py).copy()?,
        )
    };
    let target = if !func.bind(py).is_none() { func } else { afunc };
    let target_b = target.bind(py);
    let mut call_kw = bound;
    if let Some(k) = kwargs {
        for (key, v) in k.iter() {
            call_kw.set_item(key, v)?;
        }
    }
    if accepts_config {
        let mut cfg = bound_config;
        if let Some(c) = config {
            if let Ok(cd) = c.bind(py).cast::<PyDict>() {
                for (k, v) in cd.iter() {
                    cfg.set_item(k, v)?;
                }
            } else {
                cfg = PyDict::new(py);
                cfg.set_item("config", c.bind(py))?;
            }
        }
        call_kw.set_item("config", cfg)?;
    }
    let res = target_b.call((input.bind(py),), Some(&call_kw))?;
    let res = if is_awaitable(py, &res) {
        run_awaitable_sync(py, &res)?
    } else {
        res.unbind()
    };
    // If the lambda returned another runnable, invoke it with the original input.
    let res_b = res.bind(py);
    if res_b.is_instance_of::<Runnable>() {
        return invoke_from(py, res_b, input, config, None);
    }
    Ok(res)
}

fn invoke_native(
    py: Python<'_>,
    slf: &Bound<'_, Runnable>,
    r: &Bound<'_, Runnable>,
    input: Py<PyAny>,
    config: Option<&Py<PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let kind = { r.borrow().kind.clone() };
    match kind.as_str() {
        "lambda" => run_lambda_native(py, r, input, config, kwargs),
        "sequence" => {
            let steps = { r.borrow().steps.clone_ref(py) };
            let steps_b = steps.bind(py);
            let list = steps_b.cast::<PyList>()?;
            let mut current = input;
            for step in list.iter() {
                let coerced = coerce_to_runnable(py, &step)?;
                current = invoke_from(py, coerced.bind(py), current, config, kwargs)?;
            }
            Ok(current)
        }
        "parallel" => {
            let steps = { r.borrow().steps.clone_ref(py) };
            let steps_b = steps.bind(py);
            let d = steps_b.cast::<PyDict>()?;
            let out = PyDict::new(py);
            for (k, v) in d.iter() {
                let coerced = coerce_to_runnable(py, &v)?;
                let res = invoke_from(
                    py,
                    coerced.bind(py),
                    input.clone_ref(py),
                    config,
                    kwargs,
                )?;
                out.set_item(k, res)?;
            }
            Ok(out.unbind().into_any())
        }
        "passthrough" => {
            let (func, accepts) = {
                let b = r.borrow();
                (
                    b.func.clone_ref(py),
                    b.accepts_config,
                )
            };
            if !func.bind(py).is_none() {
                let fb = func.bind(py);
                if accepts {
                    let mut kw = PyDict::new(py);
                    if let Some(c) = config {
                        kw.set_item("config", c.bind(py))?;
                    }
                    fb.call((input.bind(py),), Some(&kw))?;
                } else {
                    fb.call1((input.bind(py),))?;
                }
            }
            Ok(input)
        }
        "assign" => {
            let cur = input.bind(py);
            let pd = cur.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err("The input to RunnablePassthrough.assign() must be a dict.")
            })?;
            let steps = { r.borrow().steps.clone_ref(py) };
            let steps_b = steps.bind(py);
            let sd = steps_b.cast::<PyDict>()?;
            let out = pd.copy()?;
            for (k, v) in sd.iter() {
                let coerced = coerce_to_runnable(py, &v)?;
                let res = invoke_from(
                    py,
                    coerced.bind(py),
                    input.clone_ref(py),
                    config,
                    kwargs,
                )?;
                out.set_item(k, res)?;
            }
            Ok(out.unbind().into_any())
        }
        "pick" => {
            let keys = { r.borrow().keys.clone_ref(py) };
            let cur = input.bind(py);
            let pd = cur.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err("The input to RunnablePassthrough.assign() must be a dict.")
            })?;
            let kb = keys.bind(py);
            if let Ok(s) = kb.cast::<PyString>() {
                let key = s.to_str()?;
                return Ok(match pd.get_item(key)? {
                    Some(v) => v.unbind(),
                    None => py.None(),
                });
            }
            let out = PyDict::new(py);
            for key in kb.try_iter()? {
                let key = key?;
                if let Some(v) = pd.get_item(&key)? {
                    out.set_item(key, v)?;
                } else {
                    out.set_item(key, py.None())?;
                }
            }
            Ok(out.unbind().into_any())
        }
        "branch" => {
            let (steps, default) = {
                let b = r.borrow();
                (b.steps.clone_ref(py), b.default.clone_ref(py))
            };
            let steps_b = steps.bind(py);
            if let Ok(list) = steps_b.cast::<PyList>() {
                for case in list.iter() {
                    let cb = case.cast::<PyTuple>()?;
                    let cond = cb.get_item(0)?;
                    let branch = cb.get_item(1)?;
                    let cond_r = coerce_to_runnable(py, &cond)?;
                    let test = invoke_from(
                        py,
                        cond_r.bind(py),
                        input.clone_ref(py),
                        config,
                        kwargs,
                    )?;
                    if test.bind(py).is_truthy()? {
                        let br = coerce_to_runnable(py, &branch)?;
                        return invoke_from(py, br.bind(py), input, config, kwargs);
                    }
                }
            }
            if default.bind(py).is_none() {
                return Ok(input);
            }
            let dr = coerce_to_runnable(py, default.bind(py))?;
            invoke_from(py, dr.bind(py), input, config, kwargs)
        }
        "fallback" => {
            let (primary, fallbacks, exceptions, exception_key) = {
                let b = r.borrow();
                (
                    b.primary.clone_ref(py),
                    b.fallbacks.clone_ref(py),
                    b.exceptions.clone_ref(py),
                    b.exception_key.clone(),
                )
            };
            let primary_b = primary.bind(py);
            match invoke_from(py, primary_b, input.clone_ref(py), config, kwargs) {
                Ok(res) => Ok(res),
                Err(err) => {
                    let mut cur_err = err;
                    let fb_b = fallbacks.bind(py);
                    if let Ok(list) = fb_b.cast::<PyList>() {
                        for fb in list.iter() {
                            let fb_r = coerce_to_runnable(py, &fb)?;
                            let mut inp = input.clone_ref(py);
                            if let Some(key) = &exception_key {
                                if let Ok(pd) = inp.bind(py).cast::<PyDict>() {
                                    let copy = pd.copy()?;
                                    let e = cur_err.value(py);
                                    let info = PyDict::new(py);
                                    info.set_item(
                                        "error",
                                        e.get_type().name()?.to_string(),
                                    )?;
                                    info.set_item("exception", e)?;
                                    copy.set_item(key, info)?;
                                    inp = copy.unbind().into_any();
                                }
                            }
                            match invoke_from(py, fb_r.bind(py), inp, config, kwargs) {
                                Ok(res) => return Ok(res),
                                Err(e) => cur_err = e,
                            }
                        }
                    }
                    let _ = exceptions;
                    Err(cur_err)
                }
            }
        }
        "retry" => {
            let (primary, attempts, wait_ms, exponential, retry_on) = {
                let b = r.borrow();
                (
                    b.primary.clone_ref(py),
                    b.retry_attempts.max(1),
                    b.retry_wait_ms,
                    b.retry_exponential,
                    b.retry_on.clone_ref(py),
                )
            };
            let pb = primary.bind(py);
            let retry_exc = if retry_on.bind(py).is_none() {
                py.import("builtins")?.getattr("Exception")?.unbind()
            } else {
                retry_on
            };
            let mut last_err: Option<PyErr> = None;
            for attempt in 0..attempts {
                match invoke_from(py, pb, input.clone_ref(py), config, kwargs) {
                    Ok(res) => return Ok(res),
                    Err(err) => {
                        let matches = err
                            .matches(py, retry_exc.bind(py))
                            .unwrap_or(false);
                        last_err = Some(err);
                        if !matches || attempt + 1 >= attempts {
                            break;
                        }
                        if wait_ms > 0.0 {
                            let factor = if exponential {
                                2f64.powi(attempt as i32)
                            } else {
                                1.0
                            };
                            let secs = wait_ms * factor / 1000.0;
                            py.import("time")?.call_method1("sleep", (secs,))?;
                        }
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| PyRuntimeError::new_err("retry failed")))
        }
        "bind" => {
            let (primary, bound) = {
                let b = r.borrow();
                (b.primary.clone_ref(py), b.bound.bind(py).copy()?)
            };
            let mut merged = bound;
            if let Some(k) = kwargs {
                for (key, v) in k.iter() {
                    merged.set_item(key, v)?;
                }
            }
            let p = primary.bind(py);
            if let Ok(pr) = p.cast::<Runnable>() {
                if pr.borrow().kind == "lambda" {
                    return run_lambda_native(py, pr, input, config, Some(&merged));
                }
            }
            invoke_from(py, p, input, config, Some(&merged))
        }
        "with_config" => {
            let (primary, stored) = {
                let b = r.borrow();
                (b.primary.clone_ref(py), b.config.bind(py).copy()?)
            };
            let mut merged_cfg = stored;
            if let Some(c) = config {
                if let Ok(cd) = c.bind(py).cast::<PyDict>() {
                    for (k, v) in cd.iter() {
                        merged_cfg.set_item(k, v)?;
                    }
                }
            }
            let cfg = merged_cfg.unbind().into_any();
            let p = primary.bind(py);
            invoke_from(py, p, input, Some(&cfg), kwargs)
        }
        _ => Err(PyRuntimeError::new_err(format!(
            "Unknown runnable kind: {kind}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Async invocation
// ---------------------------------------------------------------------------

pub fn ainvoke_public<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    input: Py<PyAny>,
    config: Option<&Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    if !loop_running(py) {
        let mut aw_kwargs = match kwargs {
            Some(d) => d.copy()?,
            None => PyDict::new(py),
        };
        if let Some(c) = config {
            if !c.is_none() {
                aw_kwargs.set_item("config", c)?;
            }
        }
        let args = PyTuple::new(py, [input.bind(py).clone()])?;
        return defer_method(py, obj, "ainvoke", args.as_any(), Some(&aw_kwargs));
    }
    let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
    let obj_py = obj.clone().unbind();
    let config_py = config.map(|c| c.clone().unbind());
    let kwargs_py = match kwargs {
        Some(d) => Some(d.copy()?.unbind()),
        None => None,
    };
    let fut = async move {
        ainvoke_rust(obj_py, input, config_py, kwargs_py).await
    };
    let scoped = pyo3_async_runtimes::tokio::scope(locals.clone(), fut);
    pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals, scoped)
}

fn ainvoke_rust(
    obj: Py<PyAny>,
    input: Py<PyAny>,
    config: Option<Py<PyAny>>,
    kwargs: Option<Py<PyDict>>,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = PyResult<Py<PyAny>>> + Send>> {
    Box::pin(async move {
        let kind_info = Python::attach(|py| -> PyResult<Option<(String, Py<PyAny>)>> {
            let ob = obj.bind(py);
            if let Ok(r) = ob.cast::<Runnable>() {
                let b = r.borrow();
                Ok(Some((b.kind.clone(), ob.clone().unbind())))
            } else {
                Ok(None)
            }
        })?;
        if kind_info.is_none() {
            // Delegate to Python object's ainvoke/invoke
            let awaitable = Python::attach(|py| -> PyResult<Option<Py<PyAny>>> {
                let ob = obj.bind(py);
                if ob.hasattr("ainvoke")? {
                    let kw = match &kwargs {
                        Some(d) => d.bind(py).copy()?,
                        None => PyDict::new(py),
                    };
                    if let Some(c) = &config {
                        kw.set_item("config", c.bind(py))?;
                    }
                    Ok(Some(
                        ob.call_method("ainvoke", (input.bind(py),), Some(&kw))?
                            .unbind(),
                    ))
                } else {
                    Ok(None)
                }
            })?;
            if let Some(aw) = awaitable {
                let is_aw = Python::attach(|py| is_awaitable(py, aw.bind(py)));
                if is_aw {
                    let fut = Python::attach(|py| {
                        pyo3_async_runtimes::tokio::into_future(aw.into_bound(py))
                    })?;
                    return fut.await;
                }
                return Ok(aw);
            }
            return Python::attach(|py| {
                invoke_from(
                    py,
                    obj.bind(py),
                    input,
                    config.as_ref(),
                    kwargs.as_ref().map(|d| d.bind(py)),
                )
            });
        }
        let (kind, _) = kind_info.unwrap();
        match kind.as_str() {
            "lambda" => {
                // Call lambda (sync or async) in Python, then await if needed.
                let res = Python::attach(|py| -> PyResult<(Py<PyAny>, bool)> {
                    let ob = obj.bind(py);
                    let (func, afunc, bound, accepts, stored_cfg, is_async) = {
                        let r = ob.cast::<Runnable>()?;
                        let b = r.borrow();
                        (
                            b.func.clone_ref(py),
                            b.afunc.clone_ref(py),
                            b.bound.bind(py).copy()?,
                            b.accepts_config || b.accepts_afunc_config,
                            b.config.bind(py).copy()?,
                            !b.func.bind(py).is_none() && b.afunc.bind(py).is_none(),
                        )
                    };
                    let target = if !afunc.bind(py).is_none() {
                        let _ = is_async;
                        afunc
                    } else {
                        func
                    };
                    let mut call_kw = bound;
                    if let Some(k) = &kwargs {
                        for (key, v) in k.bind(py).iter() {
                            call_kw.set_item(key, v)?;
                        }
                    }
                    if accepts {
                        let mut cfg = stored_cfg;
                        if let Some(c) = &config {
                            if let Ok(cd) = c.bind(py).cast::<PyDict>() {
                                for (k, v) in cd.iter() {
                                    cfg.set_item(k, v)?;
                                }
                            }
                        }
                        call_kw.set_item("config", cfg)?;
                    }
                    let out = target
                        .bind(py)
                        .call((input.bind(py),), Some(&call_kw))?;
                    let is_aw = is_awaitable(py, &out);
                    Ok((out.unbind(), is_aw))
                })?;
                let res = if res.1 {
                    let fut = Python::attach(|py| {
                        pyo3_async_runtimes::tokio::into_future(res.0.into_bound(py))
                    })?;
                    fut.await?
                } else {
                    res.0
                };
                // If result is a Runnable, invoke it asynchronously
                let is_runnable = Python::attach(|py| res.bind(py).is_instance_of::<Runnable>());
                if is_runnable {
                    return ainvoke_rust(res, input, config, kwargs).await;
                }
                Ok(res)
            }
            "sequence" => {
                let steps: Vec<Py<PyAny>> = Python::attach(|py| -> PyResult<_> {
                    let ob = obj.bind(py);
                    let r = ob.cast::<Runnable>()?;
                    let list = r.borrow().steps.clone_ref(py);
                    let lb = list.bind(py);
                    let l = lb.cast::<PyList>()?;
                    Ok(l.iter().map(|x| x.unbind()).collect())
                })?;
                let mut current = input;
                for step in steps {
                    let step = Python::attach(|py| coerce_to_runnable(py, step.bind(py)))?;
                    let cfg = config.as_ref().map(|c| c.clone_ref_py());
                    let kw = kwargs.as_ref().map(|d| d.clone_ref_py());
                    current = ainvoke_rust(step, current, cfg, kw).await?;
                }
                Ok(current)
            }
            "parallel" => {
                let items: Vec<(String, Py<PyAny>)> = Python::attach(|py| -> PyResult<_> {
                    let ob = obj.bind(py);
                    let r = ob.cast::<Runnable>()?;
                    let steps = r.borrow().steps.clone_ref(py);
                    let sb = steps.bind(py);
                    let d = sb.cast::<PyDict>()?;
                    let mut out = Vec::new();
                    for (k, v) in d.iter() {
                        out.push((k.extract::<String>()?, v.unbind()));
                    }
                    Ok(out)
                })?;
                let mut results = Vec::new();
                for (k, v) in items {
                    let coerced = Python::attach(|py| coerce_to_runnable(py, v.bind(py)))?;
                    let cfg = config.as_ref().map(|c| c.clone_ref_py());
                    let kw = kwargs.as_ref().map(|d| d.clone_ref_py());
                    let r = ainvoke_rust(coerced, input.clone_ref_py(), cfg, kw).await?;
                    results.push((k, r));
                }
                Python::attach(|py| {
                    let d = PyDict::new(py);
                    for (k, v) in results {
                        d.set_item(k, v)?;
                    }
                    Ok(d.unbind().into_any())
                })
            }
            "passthrough" => Python::attach(|py| {
                invoke_from(
                    py,
                    obj.bind(py),
                    input,
                    config.as_ref(),
                    kwargs.as_ref().map(|d| d.bind(py)),
                )
            }),
            "assign" | "pick" | "branch" | "fallback" | "retry" | "bind" | "with_config" => {
                // Use sync implementation for composite wrappers
                Python::attach(|py| {
                    invoke_from(
                        py,
                        obj.bind(py),
                        input,
                        config.as_ref(),
                        kwargs.as_ref().map(|d| d.bind(py)),
                    )
                })
            }
            _ => Python::attach(|py| {
                invoke_from(
                    py,
                    obj.bind(py),
                    input,
                    config.as_ref(),
                    kwargs.as_ref().map(|d| d.bind(py)),
                )
            }),
        }
    })
}

trait PyCloneRefPyExt {
    fn clone_ref_py(&self) -> Self;
}
impl<T> PyCloneRefPyExt for Py<T> {
    fn clone_ref_py(&self) -> Self {
        Python::attach(|py| self.clone_ref(py))
    }
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

#[pyclass(module = "fast_langchain.runnables")]
pub struct RustStream {
    pub items: Vec<Py<PyAny>>,
    pub idx: usize,
}

#[pymethods]
impl RustStream {
    #[new]
    fn new(items: Vec<Py<PyAny>>) -> Self {
        RustStream { items, idx: 0 }
    }

    fn __iter__(slf: &Bound<'_, Self>) -> PyResult<Py<Self>> {
        Ok(slf.clone().unbind())
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if self.idx >= self.items.len() {
            return Ok(None);
        }
        let item = self.items[self.idx].clone_ref(py);
        self.idx += 1;
        Ok(Some(item))
    }
}

fn collect_stream(py: Python<'_>, obj: &Bound<'_, PyAny>, input: Py<PyAny>, config: Option<&Py<PyAny>>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<Py<PyAny>>> {
    if let Ok(r) = obj.cast::<Runnable>() {
        let kind = { r.borrow().kind.clone() };
        match kind.as_str() {
            "sequence" => {
                let steps: Vec<Py<PyAny>> = {
                    let b = r.borrow();
                    let sb = b.steps.clone_ref(py);
                    let lb = sb.bind(py);
                    let list = lb.cast::<PyList>()?;
                    list.iter().map(|x| x.unbind()).collect()
                };
                if steps.is_empty() {
                    return Ok(vec![input]);
                }
                let mut current = input;
                for step in &steps[..steps.len() - 1] {
                    let coerced = coerce_to_runnable(py, step.bind(py))?;
                    current = invoke_from(py, coerced.bind(py), current, config, kwargs)?;
                }
                let last = coerce_to_runnable(py, steps.last().unwrap().bind(py))?;
                return collect_stream(py, last.bind(py), current, config, kwargs);
            }
            "lambda" => {
                let (func, afunc) = {
                    let b = r.borrow();
                    (b.func.clone_ref(py), b.afunc.clone_ref(py))
                };
                let out = run_lambda_native(py, r, input, config, kwargs)?;
                let out_b = out.bind(py);
                // If the lambda returned a generator/iterator (not str/list/dict), stream its items
                if !out_b.is_instance_of::<PyString>()
                    && !out_b.is_instance_of::<PyList>()
                    && !out_b.is_instance_of::<PyDict>()
                    && !out_b.is_instance_of::<PyTuple>()
                    && (out_b.hasattr("__next__")? || out_b.hasattr("__iter__")?)
                {
                    let mut items = Vec::new();
                    if out_b.hasattr("__next__")? {
                        loop {
                            match out_b.call_method0("__next__") {
                                Ok(v) => items.push(v.unbind()),
                                Err(e) => {
                                    if e.is_instance_of::<pyo3::exceptions::PyStopIteration>(py) {
                                        break;
                                    }
                                    return Err(e);
                                }
                            }
                        }
                    } else {
                        for v in out_b.try_iter()? {
                            items.push(v?.unbind());
                        }
                    }
                    let _ = (func, afunc);
                    return Ok(items);
                }
                return Ok(vec![out]);
            }
            _ => {
                let out = invoke_from(py, obj, input, config, kwargs)?;
                return Ok(vec![out]);
            }
        }
    }
    // Python runnable with a stream method
    if obj.hasattr("stream")? {
        let kw = match kwargs {
            Some(d) => d.copy()?,
            None => PyDict::new(py),
        };
        let mut kw = kw;
        if let Some(c) = config {
            kw.set_item("config", c.bind(py))?;
        }
        let it = obj.call_method("stream", (input.bind(py),), Some(&kw))?;
        let mut items = Vec::new();
        for v in it.try_iter()? {
            items.push(v?.unbind());
        }
        return Ok(items);
    }
    let out = call_python_invoke(py, obj, input, config, kwargs)?;
    Ok(vec![out])
}

// ---------------------------------------------------------------------------
// Async iteration wrapper
// ---------------------------------------------------------------------------

#[pyclass(module = "fast_langchain.runnables")]
pub struct AsyncStream {
    pub runnable: Py<PyAny>,
    pub input: Py<PyAny>,
    pub config: Option<Py<PyAny>>,
    pub kwargs: Option<Py<PyDict>>,
    pub done: Arc<Mutex<bool>>,
}

#[pymethods]
impl AsyncStream {
    fn __aiter__(slf: &Bound<'_, Self>) -> PyResult<Py<Self>> {
        Ok(slf.clone().unbind())
    }

    fn __anext__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !loop_running(py) {
            return defer_method(py, slf.as_any(), "__anext__", PyTuple::empty(py).as_any(), None);
        }
        let (runnable, input, config, kwargs, done) = {
            let b = slf.borrow();
            (
                b.runnable.clone_ref(py),
                b.input.clone_ref(py),
                b.config.as_ref().map(|c| c.clone_ref(py)),
                b.kwargs.as_ref().map(|d| d.clone_ref(py)),
                b.done.clone(),
            )
        };
        let mut done_guard = done.lock().unwrap();
        if *done_guard {
            return ready_err_future(py, PyStopAsyncIteration::new_err(""));
        }
        *done_guard = true;
        drop(done_guard);
        let awaitable = {
            let rb = runnable.bind(py);
            let kw = match &kwargs {
                Some(d) => d.bind(py).copy()?,
                None => PyDict::new(py),
            };
            if let Some(c) = &config {
                kw.set_item("config", c.bind(py))?;
            }
            if rb.hasattr("ainvoke")? {
                Some(rb.call_method("ainvoke", (input.bind(py),), Some(&kw))?.unbind())
            } else {
                None
            }
        };
        if let Some(aw) = awaitable {
            let aw_b = aw.bind(py);
            if is_awaitable(py, aw_b) {
                let fut = pyo3_async_runtimes::tokio::into_future(aw.into_bound(py))?;
                return pyo3_async_runtimes::tokio::future_into_py(py, fut);
            }
            return ready_future(py, aw);
        }
        let res = invoke_from(
            py,
            runnable.bind(py),
            input,
            config.as_ref(),
            kwargs.as_ref().map(|d| d.bind(py)),
        )?;
        ready_future(py, res)
    }
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

#[pymethods]
impl RunnableLambda {
    #[new]
    #[pyo3(signature = (func, afunc=None, name=None))]
    fn new(
        py: Python<'_>,
        func: Py<PyAny>,
        afunc: Option<Py<PyAny>>,
        name: Option<String>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let mut base = empty_runnable(py, "lambda");
        let func_b = func.bind(py);
        if !func_b.is_callable() && !func_b.hasattr("__call__")? {
            return Err(PyTypeError::new_err(
                "Expected a callable type for `func`.",
            ));
        }
        let is_async = is_coroutine_function(py, func_b);
        let chosen = if let Some(af) = afunc {
            if is_async {
                return Err(PyTypeError::new_err(
                    "Func was provided as a coroutine function, but afunc was also provided. If providing both, func should be a regular function to avoid ambiguity.",
                ));
            }
            base.func = func;
            base.afunc = af;
            base.accepts_config = signature_has_config(py, base.func.bind(py));
            base.accepts_afunc_config = signature_has_config(py, base.afunc.bind(py));
            base.afunc.bind(py).clone()
        } else if is_async {
            base.afunc = func;
            base.accepts_afunc_config = signature_has_config(py, base.afunc.bind(py));
            base.afunc.bind(py).clone()
        } else {
            base.func = func;
            base.accepts_config = signature_has_config(py, base.func.bind(py));
            base.func.bind(py).clone()
        };
        base.name = name.or_else(|| {
            chosen
                .getattr("__name__")
                .ok()
                .and_then(|n| n.extract::<String>().ok())
                .filter(|n| n != "<lambda>")
        });
        Ok(PyClassInitializer::from(base).add_subclass(RunnableLambda {}))
    }

    #[getter]
    fn func<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> Py<PyAny> {
        let b = slf.borrow();
        let r = b.as_super();
        if !r.func.bind(py).is_none() {
            r.func.clone_ref(py)
        } else {
            r.afunc.clone_ref(py)
        }
    }

    #[getter]
    fn afunc<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> Py<PyAny> {
        let b = slf.borrow();
        let r = b.as_super();
        r.afunc.clone_ref(py)
    }
}

#[pymethods]
impl RunnableSequence {
    #[new]
    #[pyo3(signature = (*steps))]
    fn new(py: Python<'_>, steps: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        let mut raw: Vec<Bound<'_, PyAny>> = Vec::new();
        if steps.len() == 1 {
            let only = steps.get_item(0)?;
            if let Ok(l) = only.cast::<PyList>() {
                for item in l.iter() {
                    raw.push(item);
                }
            } else if let Ok(t) = only.cast::<PyTuple>() {
                for item in t.iter() {
                    raw.push(item);
                }
            } else {
                raw.push(only);
            }
        } else {
            for item in steps.iter() {
                raw.push(item);
            }
        }
        let mut flat: Vec<Py<PyAny>> = Vec::new();
        for s in raw {
            let coerced = coerce_to_runnable(py, &s)?;
            let cb = coerced.bind(py);
            if let Ok(r) = cb.cast::<Runnable>() {
                if r.borrow().kind == "sequence" {
                    let inner = r.borrow().steps.clone_ref(py);
                    if let Ok(l) = inner.bind(py).cast::<PyList>() {
                        for item in l.iter() {
                            flat.push(item.unbind());
                        }
                        continue;
                    }
                }
            }
            flat.push(coerced);
        }
        let mut base = empty_runnable(py, "sequence");
        base.steps = PyList::new(py, flat)?.unbind().into_any();
        Ok(PyClassInitializer::from(base).add_subclass(RunnableSequence {}))
    }
}

#[pymethods]
impl RunnableParallel {
    #[new]
    #[pyo3(signature = (steps=None, **kwargs))]
    fn new(
        py: Python<'_>,
        steps: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let out = PyDict::new(py);
        if let Some(s) = steps {
            if !s.is_none() {
                let d = s.cast::<PyDict>().map_err(|_| {
                    PyTypeError::new_err("RunnableParallel steps must be a dict")
                })?;
                for (k, v) in d.iter() {
                    let coerced = coerce_to_runnable(py, &v)?;
                    out.set_item(k, coerced)?;
                }
            }
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let coerced = coerce_to_runnable(py, &v)?;
                out.set_item(k, coerced)?;
            }
        }
        let mut base = empty_runnable(py, "parallel");
        base.steps = out.unbind().into_any();
        Ok(PyClassInitializer::from(base).add_subclass(RunnableParallel {}))
    }
}

#[pymethods]
impl RunnablePassthrough {
    #[new]
    #[pyo3(signature = (func=None))]
    fn new(
        py: Python<'_>,
        func: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let mut base = empty_runnable(py, "passthrough");
        if let Some(f) = func {
            if !f.is_none() {
                if !f.is_callable() && !f.hasattr("__call__")? {
                    return Err(PyTypeError::new_err("func must be callable"));
                }
                base.func = f.clone().unbind();
                base.accepts_config = signature_has_config(py, f);
            }
        }
        Ok(PyClassInitializer::from(base).add_subclass(RunnablePassthrough {}))
    }

    #[classmethod]
    #[pyo3(signature = (**kwargs))]
    fn assign(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let mapper = PyDict::new(py);
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let coerced = coerce_to_runnable(py, &v)?;
                mapper.set_item(k, coerced)?;
            }
        }
        let mut base = empty_runnable(py, "assign");
        base.steps = mapper.unbind().into_any();
        let _ = cls;
        let obj = Py::new(
            py,
            PyClassInitializer::from(base).add_subclass(RunnablePassthrough {}),
        )?;
        Ok(obj.into_any())
    }
}

#[pymethods]
impl RunnableAssign {
    #[new]
    #[pyo3(signature = (mapper))]
    fn new(
        py: Python<'_>,
        mapper: &Bound<'_, PyAny>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let steps = if let Ok(r) = mapper.cast::<Runnable>() {
            if r.borrow().kind == "parallel" {
                r.borrow().steps.clone_ref(py)
            } else {
                return Err(PyTypeError::new_err(
                    "RunnableAssign mapper must be a dict or RunnableParallel",
                ));
            }
        } else if let Ok(d) = mapper.cast::<PyDict>() {
            let out = PyDict::new(py);
            for (k, v) in d.iter() {
                out.set_item(k, coerce_to_runnable(py, &v)?)?;
            }
            out.unbind().into_any()
        } else {
            return Err(PyTypeError::new_err(
                "RunnableAssign mapper must be a dict or RunnableParallel",
            ));
        };
        let mut base = empty_runnable(py, "assign");
        base.steps = steps;
        Ok(PyClassInitializer::from(base).add_subclass(RunnableAssign {}))
    }
}

#[pymethods]
impl RunnablePick {
    #[new]
    #[pyo3(signature = (keys))]
    fn new(py: Python<'_>, keys: Py<PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let mut base = empty_runnable(py, "pick");
        base.keys = keys;
        Ok(PyClassInitializer::from(base).add_subclass(RunnablePick {}))
    }

    #[getter]
    fn keys<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> Py<PyAny> {
        let b = slf.borrow();
        let base = b.as_super();
        base.keys.clone_ref(py)
    }
}

#[pymethods]
impl RunnableBranch {
    #[new]
    #[pyo3(signature = (*branches))]
    fn new(py: Python<'_>, branches: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        let cases = PyList::empty(py);
        let mut default: Option<Py<PyAny>> = None;
        let n = branches.len();
        for (i, b) in branches.iter().enumerate() {
            let is_pair = if let Ok(t) = b.cast::<PyTuple>() {
                t.len() == 2
            } else if let Ok(l) = b.cast::<PyList>() {
                l.len() == 2
            } else {
                false
            };
            if is_pair && i + 1 < n {
                let pair = if let Ok(t) = b.cast::<PyTuple>() {
                    (t.get_item(0)?, t.get_item(1)?)
                } else {
                    let l = b.cast::<PyList>()?;
                    (l.get_item(0)?, l.get_item(1)?)
                };
                let cond = coerce_to_runnable(py, &pair.0)?;
                let branch = coerce_to_runnable(py, &pair.1)?;
                let stored = PyTuple::new(py, [cond.clone_ref(py).into_bound(py), branch.clone_ref(py).into_bound(py)])?;
                cases.append(stored)?;
            } else if i + 1 == n && !is_pair {
                default = Some(coerce_to_runnable(py, &b)?);
            } else if is_pair {
                let pair = if let Ok(t) = b.cast::<PyTuple>() {
                    (t.get_item(0)?, t.get_item(1)?)
                } else {
                    let l = b.cast::<PyList>()?;
                    (l.get_item(0)?, l.get_item(1)?)
                };
                let cond = coerce_to_runnable(py, &pair.0)?;
                let branch = coerce_to_runnable(py, &pair.1)?;
                let stored = PyTuple::new(py, [cond.clone_ref(py).into_bound(py), branch.clone_ref(py).into_bound(py)])?;
                cases.append(stored)?;
            } else {
                return Err(PyValueError::new_err(
                    "Expected a 2-tuple of (condition, runnable) for RunnableBranch.",
                ));
            }
        }
        let mut base = empty_runnable(py, "branch");
        base.steps = cases.unbind().into_any();
        base.default = default.unwrap_or_else(|| py.None());
        Ok(PyClassInitializer::from(base).add_subclass(RunnableBranch {}))
    }
}

#[pymethods]
impl RunnableWithFallbacks {
    #[new]
    #[pyo3(signature = (runnable, fallbacks, exceptions_to_handle=None, exception_key=None))]
    fn new(
        py: Python<'_>,
        runnable: &Bound<'_, PyAny>,
        fallbacks: &Bound<'_, PyAny>,
        exceptions_to_handle: Option<&Bound<'_, PyAny>>,
        exception_key: Option<String>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let primary = coerce_to_runnable(py, runnable)?;
        let fbs = PyList::empty(py);
        for f in fallbacks.try_iter()? {
            fbs.append(coerce_to_runnable(py, &f?)?)?;
        }
        let mut base = empty_runnable(py, "fallback");
        base.primary = primary;
        base.fallbacks = fbs.unbind().into_any();
        base.exceptions = match exceptions_to_handle {
            Some(e) => e.clone().unbind(),
            None => py.None(),
        };
        base.exception_key = exception_key;
        Ok(PyClassInitializer::from(base).add_subclass(RunnableWithFallbacks {}))
    }
}

#[pymethods]
impl RunnableBinding {
    #[new]
    #[pyo3(signature = (bound, config=None, **kwargs))]
    fn new(
        py: Python<'_>,
        bound: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let primary = coerce_to_runnable(py, bound)?;
        let mut base = empty_runnable(py, "with_config");
        base.primary = primary;
        if let Some(c) = config {
            if let Ok(d) = c.cast::<PyDict>() {
                base.config = d.copy()?.unbind();
            }
        }
        if let Some(kw) = kwargs {
            let bd = PyDict::new(py);
            for (k, v) in kw.iter() {
                bd.set_item(k, v)?;
            }
            base.bound = bd.unbind();
        }
        Ok(PyClassInitializer::from(base).add_subclass(RunnableBinding {}))
    }
}

#[pymethods]
impl RunnableGenerator {
    #[new]
    #[pyo3(signature = (func, afunc=None))]
    fn new(
        py: Python<'_>,
        func: Py<PyAny>,
        afunc: Option<Py<PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let mut base = empty_runnable(py, "lambda");
        base.accepts_config = signature_has_config(py, func.bind(py));
        base.func = func;
        if let Some(af) = afunc {
            base.accepts_afunc_config = signature_has_config(py, af.bind(py));
            base.afunc = af;
        }
        Ok(PyClassInitializer::from(base).add_subclass(RunnableGenerator {}))
    }
}

// ---------------------------------------------------------------------------
// Runnable methods
// ---------------------------------------------------------------------------

#[pymethods]
impl Runnable {
    fn __getattr__(slf: &Bound<'_, Self>, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if name == "name" {
            return Ok(match slf.borrow().name.clone() {
                Some(n) => PyString::new(py, &n).into_any().unbind(),
                None => py.None(),
            });
        }
        Err(pyo3::exceptions::PyAttributeError::new_err(format!(
            "'{}' object has no attribute '{}'",
            slf.get_type().name()?,
            name
        )))
    }

    fn __setattr__(
        slf: &Bound<'_, Self>,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if name == "name" {
            if value.is_none() {
                slf.borrow_mut().name = None;
            } else {
                slf.borrow_mut().name = Some(value.extract::<String>()?);
            }
            return Ok(());
        }
        Err(pyo3::exceptions::PyAttributeError::new_err(format!(
            "'{}' object attribute '{}' is read-only",
            slf.get_type().name()?,
            name
        )))
    }

    #[getter]
    fn steps<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> Py<PyAny> {
        slf.borrow().steps.clone_ref(py)
    }

    #[getter]
    fn steps__<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> Py<PyAny> {
        slf.borrow().steps.clone_ref(py)
    }

    #[getter]
    fn first(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let b = slf.borrow();
        let sb = b.steps.clone_ref(py);
        if let Ok(l) = sb.bind(py).cast::<PyList>() {
            if !l.is_empty() {
                return Ok(l.get_item(0)?.unbind());
            }
        }
        if let Ok(d) = sb.bind(py).cast::<PyDict>() {
            for (_, v) in d.iter() {
                return Ok(v.unbind());
            }
        }
        Ok(py.None())
    }

    #[getter]
    fn middle(slf: &Bound<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let b = slf.borrow();
        let sb = b.steps.clone_ref(py);
        if let Ok(l) = sb.bind(py).cast::<PyList>() {
            let n = l.len();
            if n > 2 {
                let mut items = Vec::new();
                for i in 1..(n - 1) {
                    items.push(l.get_item(i)?);
                }
                return Ok(PyList::new(py, items)?.unbind().into_any());
            }
        }
        Ok(PyList::empty(py).unbind().into_any())
    }

    #[getter]
    fn last(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let b = slf.borrow();
        let sb = b.steps.clone_ref(py);
        if let Ok(l) = sb.bind(py).cast::<PyList>() {
            if !l.is_empty() {
                let len = l.len();
                return Ok(l.get_item(len - 1)?.unbind());
            }
        }
        Ok(py.None())
    }

    #[pyo3(name = "get_name", signature = (suffix=None, *, name=None))]
    fn get_name_method(
        slf: &Bound<'_, Self>,
        suffix: Option<String>,
        name: Option<String>,
    ) -> PyResult<String> {
        let py = slf.py();
        let base_name = if let Some(n) = name {
            n
        } else if let Some(n) = slf.borrow().name.clone() {
            n
        } else {
            let cls = slf.get_type();
            cls.name()?.to_string()
        };
        match suffix {
            Some(s) => Ok(format!("{base_name}{s}")),
            None => Ok(base_name),
        }
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn invoke(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        input: Py<PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let config_owned = config.map(|c| c.clone().unbind());
        let rb = slf.as_any();
        if let Ok(r) = rb.cast::<Runnable>() {
            invoke_native(py, r, r, input, config_owned.as_ref(), kwargs)
        } else {
            invoke_from(py, rb, input, config_owned.as_ref(), kwargs)
        }
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn __call__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        input: Py<PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        Self::invoke(slf, py, input, config, kwargs)
    }

    #[pyo3(signature = (inputs, config=None, return_exceptions=false, **kwargs))]
    fn batch(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        return_exceptions: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let out = PyList::empty(py);
        let config_owned = config.map(|c| c.clone().unbind());
        for inp in inputs.try_iter()? {
            let inp = inp?;
            match Self::invoke(slf, py, inp.unbind(), config, kwargs) {
                Ok(v) => out.append(v)?,
                Err(e) => {
                    if return_exceptions {
                        out.append(e.value(py))?;
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        let _ = config_owned;
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (inputs, config=None, return_exceptions=false, **kwargs))]
    fn batch_as_completed(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        return_exceptions: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let out = PyList::empty(py);
        for (i, inp) in inputs.try_iter()?.enumerate() {
            let inp = inp?;
            let res = match Self::invoke(slf, py, inp.unbind(), config, kwargs) {
                Ok(v) => v.bind(py).clone(),
                Err(e) => {
                    if return_exceptions {
                        e.value(py).clone().into_any()
                    } else {
                        return Err(e);
                    }
                }
            };
            let idx = i.into_pyobject(py)?;
            let pair = PyTuple::new(py, [idx.into_any(), res])?;
            out.append(pair)?;
        }
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn stream(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        input: Py<PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let config_owned = config.map(|c| c.clone().unbind());
        let items = collect_stream(
            py,
            slf.as_any(),
            input,
            config_owned.as_ref(),
            kwargs,
        )?;
        let stream = Py::new(py, RustStream { items, idx: 0 })?;
        Ok(stream.into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn astream(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        input: Py<PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let stream = Py::new(
            py,
            AsyncStream {
                runnable: slf.clone().unbind().into_any(),
                input,
                config: config.map(|c| c.clone().unbind()),
                kwargs: match kwargs {
                    Some(d) => Some(d.copy()?.unbind()),
                    None => None,
                },
                done: Arc::new(Mutex::new(false)),
            },
        )?;
        Ok(stream.into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn transform(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let items = PyList::empty(py);
        for chunk in input.try_iter()? {
            let chunk = chunk?;
            let part = Self::stream(slf, py, chunk.unbind(), config, kwargs)?;
            for item in part.bind(py).try_iter()? {
                items.append(item?)?;
            }
        }
        let stream = Py::new(
            py,
            RustStream {
                items: items.iter().map(|x| x.unbind()).collect(),
                idx: 0,
            },
        )?;
        Ok(stream.into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn ainvoke<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        input: Py<PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        ainvoke_public(py, slf.as_any(), input, config, kwargs)
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn __call__ainvoke<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        input: Py<PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        ainvoke_public(py, slf.as_any(), input, config, kwargs)
    }

    #[pyo3(signature = (inputs, config=None, return_exceptions=false, **kwargs))]
    fn abatch<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        return_exceptions: bool,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !loop_running(py) {
            let mut aw_kwargs = match kwargs {
                Some(d) => d.copy()?,
                None => PyDict::new(py),
            };
            if let Some(c) = config {
                if !c.is_none() {
                    aw_kwargs.set_item("config", c)?;
                }
            }
            aw_kwargs.set_item("return_exceptions", return_exceptions)?;
            let args = PyTuple::new(py, [inputs.clone()])?;
            return defer_method(py, slf.as_any(), "abatch", args.as_any(), Some(&aw_kwargs));
        }
        let inputs_owned: Vec<Py<PyAny>> = inputs
            .try_iter()?
            .map(|x| x.map(|o| o.unbind()))
            .collect::<PyResult<_>>()?;
        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let obj = slf.clone().unbind().into_any();
        let config_owned = config.map(|c| c.clone().unbind());
        let kwargs_owned = match kwargs {
            Some(d) => Some(d.copy()?.unbind()),
            None => None,
        };
        let fut = async move {
            let mut results: Vec<Py<PyAny>> = Vec::new();
            for inp in inputs_owned {
                let cfg = config_owned.as_ref().map(|c| c.clone_ref_py());
                let kw = kwargs_owned.as_ref().map(|d| d.clone_ref_py());
                match ainvoke_rust(obj.clone_ref_py(), inp, cfg, kw)
                .await
                {
                    Ok(v) => results.push(v),
                    Err(e) => {
                        if return_exceptions {
                            results.push(Python::attach(|py| e.value(py).clone().into_any().unbind()));
                        } else {
                            return Err(e);
                        }
                    }
                }
            }
            Python::attach(|py| {
                let l = PyList::empty(py);
                for r in results {
                    l.append(r)?;
                }
                Ok(l.unbind().into_any())
            })
        };
        let scoped = pyo3_async_runtimes::tokio::scope(locals.clone(), fut);
        pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals, scoped)
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn atransform<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::astream(slf, py, input.clone().unbind(), config, kwargs)
            .map(|obj| obj.into_bound(py))
    }

    fn __or__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        pipe(py, slf.as_any(), other)
    }

    fn __ror__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        ror_pipe(py, slf.as_any(), other)
    }

    #[pyo3(signature = (**kwargs))]
    fn bind<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let bound = PyDict::new(py);
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                bound.set_item(k, v)?;
            }
        }
        let rb = slf.as_any();
        if let Ok(r) = rb.cast::<Runnable>() {
            if r.borrow().kind == "lambda" {
                // bind directly onto a lambda copy
                let d = bound.unbind();
                let mut base = empty_runnable(py, "lambda");
                let b = r.borrow();
                base.func = b.func.clone_ref(py);
                base.afunc = b.afunc.clone_ref(py);
                base.name = b.name.clone();
                base.accepts_config = b.accepts_config;
                base.accepts_afunc_config = b.accepts_afunc_config;
                base.bound = d;
                drop(b);
                let obj = Py::new(
                    py,
                    PyClassInitializer::from(base).add_subclass(RunnableLambda {}),
                )?;
                return Ok(obj.into_any());
            }
        }
        let mut base = empty_runnable(py, "bind");
        base.primary = rb.clone().unbind();
        base.bound = bound.unbind();
        let obj = Py::new(
            py,
            PyClassInitializer::from(base).add_subclass(RunnableBinding {}),
        )?;
        Ok(obj.into_any())
    }

    #[pyo3(signature = (config=None, **kwargs))]
    fn with_config<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let cfg = PyDict::new(py);
        if let Some(c) = config {
            if let Ok(cd) = c.cast::<PyDict>() {
                for (k, v) in cd.iter() {
                    cfg.set_item(k, v)?;
                }
            }
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                cfg.set_item(k, v)?;
            }
        }
        let mut base = empty_runnable(py, "with_config");
        base.primary = slf.clone().unbind().into_any();
        base.config = cfg.unbind();
        let obj = Py::new(
            py,
            PyClassInitializer::from(base).add_subclass(RunnableBinding {}),
        )?;
        Ok(obj.into_any())
    }

    #[pyo3(signature = (**kwargs))]
    fn with_retry<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let mut base = empty_runnable(py, "retry");
        base.primary = slf.clone().unbind().into_any();
        base.retry_attempts = 3;
        base.retry_wait_ms = 0.0;
        base.retry_exponential = false;
        if let Some(kw) = kwargs {
            if let Some(v) = kw.get_item("stop_after_attempt")? {
                if let Ok(n) = v.extract::<usize>() {
                    base.retry_attempts = n;
                }
            }
            if let Some(v) = kw.get_item("wait_exponential_jitter")? {
                base.retry_exponential = v.is_truthy().unwrap_or(false);
            }
            if let Some(v) = kw.get_item("initial_delay")? {
                if let Ok(f) = v.extract::<f64>() {
                    base.retry_wait_ms = f * 1000.0;
                }
            }
            if let Some(v) = kw.get_item("retry_if_exception_type")? {
                base.retry_on = v.unbind().into_any();
            }
        }
        let obj = Py::new(
            py,
            PyClassInitializer::from(base).add_subclass(RunnableWithFallbacks {}),
        )?;
        Ok(obj.into_any())
    }

    #[pyo3(signature = (fallbacks, exceptions_to_handle=None, exception_key=None))]
    fn with_fallbacks<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        fallbacks: &Bound<'py, PyAny>,
        exceptions_to_handle: Option<&Bound<'py, PyAny>>,
        exception_key: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let cls = py
            .import("fast_langchain.runnables")?
            .getattr("RunnableWithFallbacks")?;
        let d = PyDict::new(py);
        d.set_item("runnable", slf)?;
        d.set_item("fallbacks", fallbacks)?;
        if let Some(e) = exceptions_to_handle {
            d.set_item("exceptions_to_handle", e)?;
        }
        if let Some(k) = exception_key {
            d.set_item("exception_key", k)?;
        }
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[pyo3(signature = (keys))]
    fn pick<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        keys: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let picker = new_pick(py, keys)?;
        new_sequence(py, vec![slf.clone().unbind().into_any(), picker])
    }

    fn with_listeners<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let _ = py;
        Ok(slf.clone().unbind().into_any())
    }

    fn with_alisteners<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let _ = py;
        Ok(slf.clone().unbind().into_any())
    }

    fn with_types<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let _ = py;
        Ok(slf.clone().unbind().into_any())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let b = slf.borrow();
        match b.kind.as_str() {
            "lambda" => {
                let n = b.name.clone().unwrap_or_else(|| "lambda".to_string());
                Ok(format!("RunnableLambda({n})"))
            }
            "sequence" => {
                let steps = b.steps.clone_ref(py);
                let repr = steps.bind(py).repr()?.to_string_lossy().to_string();
                Ok(format!("RunnableSequence({repr})"))
            }
            "parallel" => {
                let steps = b.steps.clone_ref(py);
                let repr = steps.bind(py).repr()?.to_string_lossy().to_string();
                Ok(format!("RunnableParallel({repr})"))
            }
            "passthrough" => Ok("RunnablePassthrough()".to_string()),
            other => Ok(format!("Runnable(kind={other})")),
        }
    }
}

// ---------------------------------------------------------------------------
// Pipe helpers
// ---------------------------------------------------------------------------

pub fn pipe<'py>(
    py: Python<'py>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let l = coerce_to_runnable(py, left)?;
    let r = coerce_to_runnable(py, right)?;
    new_sequence(py, vec![l, r])
}

pub fn ror_pipe<'py>(
    py: Python<'py>,
    right: &Bound<'py, PyAny>,
    left: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let l = coerce_to_runnable(py, left)?;
    let r = coerce_to_runnable(py, right)?;
    new_sequence(py, vec![l, r])
}

#[pyfunction]
pub fn chain<'py>(
    py: Python<'py>,
    steps: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut vec = Vec::new();
    for s in steps.try_iter()? {
        vec.push(s?.unbind());
    }
    new_sequence(py, vec)
}

#[pyfunction]
#[pyo3(signature = (*runnables))]
pub fn _pipe_many(py: Python<'_>, runnables: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
    let mut vec = Vec::new();
    for r in runnables.iter() {
        vec.push(r.unbind());
    }
    new_sequence(py, vec)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Runnable>()?;
    m.add_class::<RunnableLambda>()?;
    m.add_class::<RunnableSequence>()?;
    m.add_class::<RunnableParallel>()?;
    m.add_class::<RunnablePassthrough>()?;
    m.add_class::<RunnableAssign>()?;
    m.add_class::<RunnablePick>()?;
    m.add_class::<RunnableBranch>()?;
    m.add_class::<RunnableWithFallbacks>()?;
    m.add_class::<RunnableBinding>()?;
    m.add_class::<RunnableGenerator>()?;
    m.add_class::<RustStream>()?;
    m.add_class::<AsyncStream>()?;
    m.add_function(wrap_pyfunction!(chain, m)?)?;
    m.add_function(wrap_pyfunction!(_pipe_many, m)?)?;
    Ok(())
}
