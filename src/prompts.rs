use std::collections::BTreeSet;

use pyo3::exceptions::{PyImportError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyAnyMethods, PyDict, PyDictMethods, PyInt, PyList, PyListMethods, PySlice, PyString,
    PyStringMethods, PyTuple, PyType,
};

use crate::documents::{document_metadata, document_page_content};
use crate::messages::{
    convert_one_message, convert_to_messages_bound, get_buffer_string, BaseMessage,
};
use crate::prompt_values::{ChatPromptValue, PromptValue, StringPromptValue};
use crate::util::{dict_or_empty, extract_str_opt, kw_get, opt_to_py, require_str};

// ---------------------------------------------------------------------------
// Template rendering (f-string, mustache, jinja2 bridge)
// ---------------------------------------------------------------------------

enum FSeg {
    Lit(String),
    Field {
        name: String,
        conv: Option<char>,
        spec: Option<String>,
    },
}

fn parse_fstring(template: &str) -> Result<Vec<FSeg>, String> {
    let chars: Vec<char> = template.chars().collect();
    let mut out = Vec::new();
    let mut lit = String::new();
    let mut i = 0usize;
    let n = chars.len();
    while i < n {
        let c = chars[i];
        if c == '{' {
            if i + 1 < n && chars[i + 1] == '{' {
                lit.push('{');
                i += 2;
                continue;
            }
            if !lit.is_empty() {
                out.push(FSeg::Lit(std::mem::take(&mut lit)));
            }
            // find matching close brace, honoring nested braces in format spec
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < n && depth > 0 {
                match chars[j] {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    _ => {}
                }
                if depth == 0 {
                    break;
                }
                j += 1;
            }
            if depth != 0 || j >= n {
                return Err("Single '{' encountered in format string".to_string());
            }
            let field: String = chars[i + 1..j].iter().collect();
            out.push(parse_field(&field)?);
            i = j + 1;
        } else if c == '}' {
            if i + 1 < n && chars[i + 1] == '}' {
                lit.push('}');
                i += 2;
                continue;
            }
            return Err("Single '}' encountered in format string".to_string());
        } else {
            lit.push(c);
            i += 1;
        }
    }
    if !lit.is_empty() {
        out.push(FSeg::Lit(lit));
    }
    Ok(out)
}

fn parse_field(field: &str) -> Result<FSeg, String> {
    // split field name, conversion and format spec at top level
    let chars: Vec<char> = field.chars().collect();
    let mut depth = 0i32;
    let mut in_quote: Option<char> = None;
    let mut name_end = chars.len();
    let mut conv: Option<char> = None;
    let mut spec_start: Option<usize> = None;
    let mut k = 0usize;
    while k < chars.len() {
        let c = chars[k];
        if let Some(q) = in_quote {
            if c == q {
                in_quote = None;
            }
            k += 1;
            continue;
        }
        match c {
            '\'' | '"' => in_quote = Some(c),
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            '!' if depth == 0 && (k + 1 >= chars.len() || chars[k + 1] != '=') => {
                if name_end == chars.len() {
                    name_end = k;
                }
                if k + 1 < chars.len() {
                    conv = Some(chars[k + 1]);
                    k += 2;
                    continue;
                }
            }
            ':' if depth == 0 => {
                if name_end == chars.len() {
                    name_end = k;
                }
                spec_start = Some(k + 1);
                break;
            }
            _ => {}
        }
        k += 1;
    }
    let name: String = chars[..name_end].iter().collect();
    if name.trim().is_empty() {
        return Err("Positional arguments are not supported in prompt templates.".to_string());
    }
    if name.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
        return Err("Positional arguments are not supported in prompt templates.".to_string());
    }
    let spec = spec_start.map(|s| chars[s..].iter().collect::<String>());
    Ok(FSeg::Field { name, conv, spec })
}

fn split_field_access(name: &str) -> (String, Vec<Access>) {
    let chars: Vec<char> = name.chars().collect();
    let mut base = String::new();
    let mut accesses = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '.' || c == '[' {
            break;
        }
        base.push(c);
        i += 1;
    }
    while i < chars.len() {
        if chars[i] == '.' {
            i += 1;
            let mut ident = String::new();
            while i < chars.len() && chars[i] != '.' && chars[i] != '[' {
                ident.push(chars[i]);
                i += 1;
            }
            accesses.push(Access::Attr(ident));
        } else if chars[i] == '[' {
            i += 1;
            let mut idx = String::new();
            while i < chars.len() && chars[i] != ']' {
                idx.push(chars[i]);
                i += 1;
            }
            if i < chars.len() && chars[i] == ']' {
                i += 1;
            }
            accesses.push(Access::Index(idx));
        } else {
            i += 1;
        }
    }
    (base, accesses)
}

enum Access {
    Attr(String),
    Index(String),
}

fn resolve_field<'py>(
    py: Python<'py>,
    kwargs: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (base, accesses) = split_field_access(name);
    let mut cur = kwargs
        .get_item(&base)?
        .ok_or_else(|| PyKeyError::new_err(base.clone()))?;
    for acc in accesses {
        cur = match acc {
            Access::Attr(a) => cur.getattr(a)?,
            Access::Index(raw) => {
                let idx = raw.trim();
                if (idx.starts_with('\'') && idx.ends_with('\'') && idx.len() >= 2)
                    || (idx.starts_with('"') && idx.ends_with('"') && idx.len() >= 2)
                {
                    let key = &idx[1..idx.len() - 1];
                    cur.get_item(key)?
                } else if let Ok(i) = idx.parse::<i64>() {
                    cur.get_item(i)?
                } else {
                    let key = cur.get_item(idx)?;
                    key
                }
            }
        };
    }
    Ok(cur)
}

fn field_to_str<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    conv: Option<char>,
    spec: Option<&str>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<String> {
    let converted = match conv {
        Some('r') => value.repr()?.into_any(),
        Some('s') => value.str()?.into_any(),
        Some('a') => value.py().import("builtins")?.getattr("ascii")?.call1((value,))?,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "Unknown conversion specifier {other}"
            )))
        }
        None => value.clone(),
    };
    if let Some(sp) = spec {
        let resolved = if sp.contains('{') {
            let segs = parse_fstring(sp).map_err(PyValueError::new_err)?;
            render_segments(py, &segs, kwargs)?
        } else {
            sp.to_string()
        };
        let formatted = py
            .import("builtins")?
            .getattr("format")?
            .call1((&converted, resolved))?;
        Ok(formatted.str()?.to_string_lossy().to_string())
    } else if let Ok(s) = converted.cast::<PyString>() {
        Ok(s.to_str()?.to_string())
    } else {
        Ok(converted.str()?.to_string_lossy().to_string())
    }
}

fn render_segments(py: Python<'_>, segs: &[FSeg], kwargs: &Bound<'_, PyDict>) -> PyResult<String> {
    let mut out = String::new();
    for seg in segs {
        match seg {
            FSeg::Lit(s) => out.push_str(s),
            FSeg::Field { name, conv, spec } => {
                let value = resolve_field(py, kwargs, name)?;
                out.push_str(&field_to_str(py, &value, *conv, spec.as_deref(), kwargs)?);
            }
        }
    }
    Ok(out)
}

pub fn template_variables_fstring(template: &str) -> Result<Vec<String>, String> {
    let segs = parse_fstring(template)?;
    let mut set = BTreeSet::new();
    for seg in segs {
        if let FSeg::Field { name, .. } = seg {
            let (base, _) = split_field_access(&name);
            set.insert(base);
        }
    }
    Ok(set.into_iter().collect())
}

// ---------------------------------------------------------------------------
// Mustache renderer
// ---------------------------------------------------------------------------

enum MTok {
    Text(String),
    Var(String, bool), // name, escape
    Section(String, bool, usize), // name, inverted, end index (exclusive)
}

fn parse_mustache(template: &str) -> Result<Vec<MTok>, String> {
    let chars: Vec<char> = template.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut tokens: Vec<MTok> = Vec::new();
    let mut text = String::new();
    while i < n {
        if i + 1 < n && chars[i] == '{' && chars[i + 1] == '{' {
            if !text.is_empty() {
                tokens.push(MTok::Text(std::mem::take(&mut text)));
            }
            let triple = i + 2 < n && chars[i + 2] == '{';
            let start = i + if triple { 3 } else { 2 };
            let close_pat: &[char] = if triple { &['}', '}', '}'] } else { &['}', '}'] };
            let mut j = start;
            let mut found = None;
            while j + close_pat.len() <= n {
                if chars[j..j + close_pat.len()] == *close_pat {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            let Some(end) = found else {
                return Err("Unclosed mustache tag".to_string());
            };
            let inner: String = chars[start..end].iter().collect();
            let inner = inner.trim();
            i = end + close_pat.len();
            if inner.is_empty() {
                continue;
            }
            if let Some(comment) = inner.strip_prefix('!') {
                let _ = comment;
                continue;
            }
            if let Some(rest) = inner.strip_prefix('#') {
                tokens.push(MTok::Section(rest.trim().to_string(), false, 0));
            } else if let Some(rest) = inner.strip_prefix('^') {
                tokens.push(MTok::Section(rest.trim().to_string(), true, 0));
            } else if let Some(rest) = inner.strip_prefix('/') {
                let name = rest.trim().to_string();
                // Match nearest pending section
                let mut idx = None;
                for k in (0..tokens.len()).rev() {
                    if let MTok::Section(nm, _, 0) = &tokens[k] {
                        if nm == &name {
                            idx = Some(k);
                            break;
                        }
                    }
                }
                let Some(k) = idx else {
                    return Err(format!("Unclosed mustache section: {name}"));
                };
                let end_idx = tokens.len();
                if let MTok::Section(_, _, e) = &mut tokens[k] {
                    *e = end_idx;
                }
            } else {
                let (name, escape) = if let Some(rest) = inner.strip_prefix('&') {
                    (rest.trim().to_string(), false)
                } else {
                    (inner.to_string(), !triple)
                };
                tokens.push(MTok::Var(name, escape));
            }
        } else {
            text.push(chars[i]);
            i += 1;
        }
    }
    if !text.is_empty() {
        tokens.push(MTok::Text(text));
    }
    Ok(tokens)
}

fn mustache_lookup<'py>(
    contexts: &[Bound<'py, PyAny>],
    name: &str,
) -> Option<Bound<'py, PyAny>> {
    let py = contexts.last()?.py();
    if name == "." {
        return contexts.last().cloned();
    }
    for ctx in contexts.iter().rev() {
        let mut cur = ctx.clone();
        let mut ok = true;
        for part in name.split('.') {
            if let Ok(d) = cur.cast::<PyDict>() {
                if let Ok(Some(v)) = d.get_item(part) {
                    cur = v;
                } else {
                    ok = false;
                    break;
                }
            } else if let Ok(v) = cur.getattr(part) {
                cur = v;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(cur);
        }
    }
    let _ = py;
    None
}

fn mustache_truthy(obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_none() {
        return false;
    }
    if let Ok(b) = obj.extract::<bool>() {
        if obj.is_instance_of::<pyo3::types::PyBool>() {
            return b;
        }
    }
    if let Ok(l) = obj.cast::<PyList>() {
        return !l.is_empty();
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return !d.is_empty();
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return !s.to_str().map(|x| x.is_empty()).unwrap_or(true);
    }
    true
}

fn mustache_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_mustache_tokens<'py>(
    tokens: &[MTok],
    start: usize,
    end: usize,
    contexts: &mut Vec<Bound<'py, PyAny>>,
) -> PyResult<String> {
    let py = contexts.last().map(|c| c.py()).unwrap();
    let mut out = String::new();
    let mut i = start;
    while i < end {
        match &tokens[i] {
            MTok::Text(t) => out.push_str(t),
            MTok::Var(name, escape) => {
                if let Some(v) = mustache_lookup(contexts, name) {
                    let s = if let Ok(ps) = v.cast::<PyString>() {
                        ps.to_str()?.to_string()
                    } else {
                        v.str()?.to_string_lossy().to_string()
                    };
                    if *escape {
                        out.push_str(&mustache_escape(&s));
                    } else {
                        out.push_str(&s);
                    }
                }
            }
            MTok::Section(name, inverted, sec_end) => {
                let val = mustache_lookup(contexts, name);
                let truthy = val.as_ref().map(mustache_truthy).unwrap_or(false);
                if *inverted {
                    if !truthy {
                        out.push_str(&render_mustache_tokens(
                            tokens,
                            i + 1,
                            *sec_end,
                            contexts,
                        )?);
                    }
                } else if truthy {
                    let v = val.unwrap();
                    if let Ok(list) = v.cast::<PyList>() {
                        for item in list.iter() {
                            contexts.push(item);
                            out.push_str(&render_mustache_tokens(
                                tokens,
                                i + 1,
                                *sec_end,
                                contexts,
                            )?);
                            contexts.pop();
                        }
                    } else if v.is_instance_of::<PyDict>() {
                        contexts.push(v);
                        out.push_str(&render_mustache_tokens(
                            tokens,
                            i + 1,
                            *sec_end,
                            contexts,
                        )?);
                        contexts.pop();
                    } else {
                        out.push_str(&render_mustache_tokens(
                            tokens,
                            i + 1,
                            *sec_end,
                            contexts,
                        )?);
                    }
                }
                i = *sec_end;
                continue;
            }
        }
        i += 1;
    }
    let _ = py;
    Ok(out)
}

pub fn template_variables_mustache(template: &str) -> Result<Vec<String>, String> {
    let tokens = parse_mustache(template)?;
    let mut set = BTreeSet::new();
    for t in tokens {
        match t {
            MTok::Var(n, _) => {
                if n != "." {
                    set.insert(n.split('.').next().unwrap_or(&n).to_string());
                }
            }
            MTok::Section(n, _, end) => {
                if end != 0 && n != "." {
                    set.insert(n.split('.').next().unwrap_or(&n).to_string());
                }
            }
            _ => {}
        }
    }
    Ok(set.into_iter().collect())
}

fn render_mustache(template: &str, kwargs: &Bound<'_, PyDict>) -> PyResult<String> {
    let tokens = parse_mustache(template).map_err(PyValueError::new_err)?;
    let py = kwargs.py();
    let mut contexts: Vec<Bound<'_, PyAny>> = vec![kwargs.as_any().clone()];
    let out = render_mustache_tokens(&tokens, 0, tokens.len(), &mut contexts)?;
    let _ = py;
    Ok(out)
}

fn render_jinja2(
    py: Python<'_>,
    template: &str,
    kwargs: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let jinja2 = py
        .import("jinja2")
        .map_err(|_| PyImportError::new_err("jinja2 not installed"))?;
    let sandbox = jinja2.getattr("sandbox")?;
    let env_cls = sandbox.getattr("SandboxedEnvironment")?;
    let env = env_cls.call0()?;
    let tmpl = env.call_method1("from_string", (template,))?;
    let rendered = tmpl.call_method("render", (), Some(kwargs))?;
    Ok(rendered.extract::<String>()?)
}

fn jinja2_vars(py: Python<'_>, template: &str) -> PyResult<Vec<String>> {
    let jinja2 = py
        .import("jinja2")
        .map_err(|_| PyImportError::new_err("jinja2 not installed"))?;
    let sandbox = jinja2.getattr("sandbox")?;
    let env = sandbox.getattr("SandboxedEnvironment")?.call0()?;
    let ast = env.call_method1("parse", (template,))?;
    let meta = jinja2.getattr("meta")?;
    let vars = meta.call_method1("find_undeclared_variables", (ast,))?;
    let mut v: Vec<String> = vars
        .try_iter()?
        .filter_map(|x| x.ok()?.extract::<String>().ok())
        .collect();
    v.sort();
    Ok(v)
}

pub fn extract_variables(
    py: Python<'_>,
    template: &str,
    template_format: &str,
) -> PyResult<Vec<String>> {
    match template_format {
        "f-string" => template_variables_fstring(template)
            .map_err(|e| PyValueError::new_err(format!("Invalid template: {e}"))),
        "mustache" => template_variables_mustache(template)
            .map_err(|e| PyValueError::new_err(format!("Invalid template: {e}"))),
        "jinja2" => jinja2_vars(py, template),
        other => Err(PyValueError::new_err(format!(
            "Unsupported template format: {other}"
        ))),
    }
}

pub fn render_template(
    template: &str,
    template_format: &str,
    kwargs: &Bound<'_, PyDict>,
) -> PyResult<String> {
    match template_format {
        "f-string" => {
            let segs = parse_fstring(template)
                .map_err(|e| PyValueError::new_err(format!("Invalid template: {e}")))?;
            render_segments(kwargs.py(), &segs, kwargs)
        }
        "mustache" => render_mustache(template, kwargs),
        "jinja2" => render_jinja2(kwargs.py(), template, kwargs),
        other => Err(PyValueError::new_err(format!(
            "Unsupported template format: {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn kwargs_to_dict<'py>(
    py: Python<'py>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Py<PyDict>> {
    match kwargs {
        None => Ok(PyDict::new(py).unbind()),
        Some(d) => Ok(d.copy()?.unbind()),
    }
}

fn merge_partial_and_kwargs(
    py: Python<'_>,
    partial: &Py<PyDict>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    for (k, v) in partial.bind(py).iter() {
        if v.is_callable() {
            out.set_item(k, v.call0()?)?;
        } else {
            out.set_item(k, v)?;
        }
    }
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            out.set_item(k, v)?;
        }
    }
    Ok(out.unbind())
}

fn input_to_dict(py: Python<'_>, input: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
    if let Ok(d) = input.cast::<PyDict>() {
        return Ok(d.copy()?.unbind());
    }
    if input.hasattr("keys")? {
        let dict_cls = py.import("builtins")?.getattr("dict")?;
        let d = dict_cls.call1((input,))?;
        if let Ok(pd) = d.cast::<PyDict>() {
            return Ok(pd.copy()?.unbind());
        }
    }
    Err(PyTypeError::new_err(
        "Expected a mapping type as input to prompt template.",
    ))
}

fn callable_or_value<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if v.is_callable() {
        v.call0()
    } else {
        Ok(v.clone())
    }
}

fn list_from_strs(py: Python<'_>, vars: &[String]) -> PyResult<Py<PyList>> {
    let arr: Vec<&str> = vars.iter().map(|s| s.as_str()).collect();
    Ok(PyList::new(py, arr)?.unbind())
}

pub fn format_document<'py>(
    py: Python<'py>,
    doc: &Bound<'py, PyAny>,
    prompt: &Bound<'py, PyAny>,
) -> PyResult<String> {
    let content = document_page_content(py, doc)?;
    let metadata = document_metadata(py, doc)?;
    let mut vars = metadata.copy()?;
    vars.set_item("page_content", content)?;
    let formatted = prompt.call_method("format", (), Some(&vars))?;
    Ok(formatted.extract::<String>()?)
}

// ---------------------------------------------------------------------------
// BasePromptTemplate
// ---------------------------------------------------------------------------

#[pyclass(subclass, module = "fast_langchain.prompts")]
pub struct BasePromptTemplate {
    pub input_variables: Vec<String>,
    pub partial_variables: Py<PyDict>,
    pub template_format: String,
    pub validate_template: bool,
    pub extra: Py<PyDict>,
}

#[pymethods]
impl BasePromptTemplate {
    #[getter]
    fn input_variables(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        list_from_strs(py, &self.input_variables)
    }

    #[setter]
    fn set_input_variables(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut vars = Vec::new();
        for item in value.try_iter()? {
            vars.push(item?.extract::<String>()?);
        }
        self.input_variables = vars;
        Ok(())
    }

    #[getter]
    fn partial_variables<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.partial_variables.bind(py).clone()
    }

    #[setter]
    fn set_partial_variables(&mut self, value: Py<PyDict>) {
        self.partial_variables = value;
    }

    #[getter]
    fn template_format(&self) -> String {
        self.template_format.clone()
    }

    #[setter]
    fn set_template_format(&mut self, value: String) {
        self.template_format = value;
    }

    #[getter]
    fn validate_template(&self) -> bool {
        self.validate_template
    }

    #[setter]
    fn set_validate_template(&mut self, value: bool) {
        self.validate_template = value;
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
            "prompts".to_string(),
            "base".to_string(),
        ]
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn invoke<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (config, kwargs);
        let obj = slf.clone().into_any();
        prompt_invoke_any(py, &obj, input)
    }

    #[pyo3(signature = (inputs, config=None, **kwargs))]
    fn batch<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (config, kwargs);
        let out = PyList::empty(py);
        for inp in inputs.try_iter()? {
            out.append(prompt_invoke_any(py, slf.as_any(), &inp?)?)?;
        }
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn ainvoke<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = Self::invoke(slf, py, input, config, kwargs)?;
        crate::runnables::ready_future(py, res)
    }

    #[pyo3(signature = (inputs, config=None, **kwargs))]
    fn abatch<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = Self::batch(slf, py, inputs, config, kwargs)?;
        crate::runnables::ready_future(py, res)
    }

    #[pyo3(signature = (inputs, config=None, kwargs=None, return_exceptions=false))]
    fn batch_as_completed<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
        return_exceptions: bool,
    ) -> PyResult<Py<PyAny>> {
        let _ = return_exceptions;
        let out = PyList::empty(py);
        for (i, inp) in inputs.try_iter()?.enumerate() {
            let inp = inp?;
            let res = prompt_invoke_any(py, slf.as_any(), &inp)?;
            let pair = PyTuple::new(py, [i.into_pyobject(py)?.into_any(), res.into_bound(py)])?;
            out.append(pair)?;
        }
        Ok(out.unbind().into_any())
    }

    fn __or__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        crate::runnables::pipe(py, slf.as_any(), other)
    }

    fn __ror__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        crate::runnables::ror_pipe(py, slf.as_any(), other)
    }

    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(v) = self.extra.bind(py).get_item(name)? {
            return Ok(v.unbind());
        }
        Err(pyo3::exceptions::PyAttributeError::new_err(format!(
            "prompt template has no attribute '{name}'"
        )))
    }
}

fn prompt_invoke_any(
    py: Python<'_>,
    prompt: &Bound<'_, PyAny>,
    input: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    // Support PromptValue / BaseMessage / non-mapping inputs by delegating
    let mapping = input_to_dict(py, input)?;
    let res = prompt.call_method("format_prompt", (), Some(mapping.bind(py)))?;
    Ok(res.unbind())
}

// ---------------------------------------------------------------------------
// PromptTemplate
// ---------------------------------------------------------------------------

#[pyclass(extends = BasePromptTemplate, module = "fast_langchain.prompts")]
pub struct PromptTemplate {
    pub template: String,
}

fn build_prompt_base(
    py: Python<'_>,
    template: &str,
    partial_variables: Option<&Bound<'_, PyAny>>,
    template_format: &str,
    validate_template: bool,
    extra: Option<&Bound<'_, PyDict>>,
) -> PyResult<(BasePromptTemplate, Vec<String>)> {
    if template_format == "mustache" && validate_template {
        return Err(PyValueError::new_err(
            "Mustache templates cannot be validated.",
        ));
    }
    let partial = dict_or_empty(py, partial_variables)?;
    let template_vars = extract_variables(py, template, template_format)?;
    let partial_keys: Vec<String> = partial
        .bind(py)
        .keys()
        .iter()
        .filter_map(|k| k.extract::<String>().ok())
        .collect();
    if validate_template {
        if template_format == "mustache" {
            return Err(PyValueError::new_err(
                "Mustache templates cannot be validated.",
            ));
        }
    }
    let input_variables: Vec<String> = template_vars
        .into_iter()
        .filter(|v| !partial_keys.contains(v))
        .collect();
    let extra_dict = match extra {
        Some(d) => d.copy()?.unbind(),
        None => PyDict::new(py).unbind(),
    };
    let base = BasePromptTemplate {
        input_variables,
        partial_variables: partial,
        template_format: template_format.to_string(),
        validate_template,
        extra: extra_dict,
    };
    Ok((base, partial_keys))
}

fn extra_kwargs_to_dict<'py>(
    py: Python<'py>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    match kwargs {
        None => Ok(None),
        Some(d) => {
            let c = d.copy()?;
            for k in [
                "template",
                "input_variables",
                "partial_variables",
                "template_format",
                "validate_template",
                "messages",
            ] {
                c.del_item(k).ok();
            }
            Ok(Some(c))
        }
    }
}

#[pymethods]
impl PromptTemplate {
    #[new]
    #[pyo3(signature = (template=None, input_variables=None, partial_variables=None, template_format="f-string", validate_template=false, **kwargs))]
    fn new(
        py: Python<'_>,
        template: Option<&Bound<'_, PyAny>>,
        input_variables: Option<&Bound<'_, PyAny>>,
        partial_variables: Option<&Bound<'_, PyAny>>,
        template_format: &str,
        validate_template: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let provided_vars: Option<Vec<String>> = match input_variables {
            Some(v) if !v.is_none() => {
                let mut out = Vec::new();
                for item in v.try_iter()? {
                    out.push(item?.extract::<String>()?);
                }
                Some(out)
            }
            _ => None,
        };
        let template = match template {
            Some(t) => {
                if t.is_none() {
                    None
                } else {
                    Some(t.extract::<String>().map_err(|_| {
                        PyTypeError::new_err("template must be a string")
                    })?)
                }
            }
            None => kw_get(kwargs, "template")?
                .and_then(|v| v.extract::<String>().ok()),
        };
        let template = template
            .ok_or_else(|| PyValueError::new_err("PromptTemplate requires 'template'"))?;
        if validate_template {
            if template_format == "mustache" {
                return Err(PyValueError::new_err(
                    "Mustache templates cannot be validated.",
                ));
            }
            let mut given = provided_vars.clone().ok_or_else(|| {
                PyValueError::new_err("Input variables must be provided to validate the template.")
            })?;
            let partial = dict_or_empty(py, partial_variables)?;
            for k in partial.bind(py).keys() {
                given.push(k.extract::<String>()?);
            }
            let mut expected = extract_variables(py, &template, template_format)?;
            given.sort();
            given.dedup();
            expected.sort();
            expected.dedup();
            if given != expected {
                return Err(PyValueError::new_err(
                    "Invalid prompt schema; check for mismatched or missing input parameters.",
                ));
            }
        }
        let extra = extra_kwargs_to_dict(py, kwargs)?;
        let (base, _) = build_prompt_base(
            py,
            &template,
            partial_variables,
            template_format,
            validate_template,
            extra.as_ref(),
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(PromptTemplate { template }))
    }

    #[getter]
    fn template(&self) -> String {
        self.template.clone()
    }

    #[setter]
    fn set_template(&mut self, value: String) {
        self.template = value;
    }

    #[classmethod]
    #[pyo3(signature = (template, *, template_format="f-string", partial_variables=None, **kwargs))]
    fn from_template(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        template: &str,
        template_format: &str,
        partial_variables: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("template", template)?;
        d.set_item("template_format", template_format)?;
        if let Some(p) = partial_variables {
            d.set_item("partial_variables", p)?;
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[classmethod]
    #[pyo3(signature = (template_file, *, encoding=None, **kwargs))]
    fn from_file(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        template_file: &Bound<'_, PyAny>,
        encoding: Option<&str>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let path = template_file.str()?.to_string_lossy().to_string();
        let content = std::fs::read_to_string(&path)
            .or_else(|_| {
                if let Some(enc) = encoding {
                    if enc.eq_ignore_ascii_case("utf-8") {
                        std::fs::read_to_string(&path)
                    } else {
                        Err(std::io::Error::new(
                            std::io::ErrorKind::Unsupported,
                            "encoding",
                        ))
                    }
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::Unsupported,
                        "encoding",
                    ))
                }
            })
            .map_err(|e| {
                PyValueError::new_err(format!("Could not read template file {path}: {e}"))
            })?;
        let d = PyDict::new(py);
        d.set_item("template", content)?;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[classmethod]
    #[pyo3(signature = (examples, suffix, input_variables, example_separator="\n\n", prefix="", **kwargs))]
    fn from_examples(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        examples: Vec<String>,
        suffix: &str,
        input_variables: &Bound<'_, PyAny>,
        example_separator: &str,
        prefix: &str,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let mut parts: Vec<String> = vec![prefix.to_string()];
        parts.extend(examples);
        parts.push(suffix.to_string());
        let template = parts.join(example_separator);
        let d = PyDict::new(py);
        d.set_item("template", template)?;
        d.set_item("input_variables", input_variables)?;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[pyo3(signature = (**kwargs))]
    fn format(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<String> {
        let base = self_.as_super();
        let merged = merge_partial_and_kwargs(py, &base.partial_variables, kwargs)?;
        render_template(
            &self_.template,
            &base.template_format,
            merged.bind(py),
        )
    }

    #[pyo3(signature = (**kwargs))]
    fn format_prompt(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let s = Self::format(self_, py, kwargs)?;
        let pv = Py::new(
            py,
            PyClassInitializer::from(PromptValue {}).add_subclass(StringPromptValue { text: s }),
        )?;
        Ok(pv.into_any())
    }

    #[pyo3(signature = (**kwargs))]
    fn aformat<'py>(
        self_: PyRef<'py, Self>,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let s = Self::format(self_, py, kwargs)?;
        crate::runnables::ready_future(py, pyo3::IntoPyObjectExt::into_py_any(s, py)?)
    }

    #[pyo3(signature = (**kwargs))]
    fn partial<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let borrow = slf.borrow();
        let base = borrow.as_super();
        let new_partial = PyDict::new(py);
        for (k, v) in base.partial_variables.bind(py).iter() {
            new_partial.set_item(k, v)?;
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                new_partial.set_item(k, v)?;
            }
        }
        let d = PyDict::new(py);
        d.set_item("template", &borrow.template)?;
        d.set_item("template_format", &base.template_format)?;
        d.set_item("partial_variables", new_partial)?;
        d.set_item("validate_template", base.validate_template)?;
        let obj = slf.get_type().call((), Some(&d))?;
        Ok(obj.unbind())
    }

    fn __add__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let me = slf.borrow();
        let base = me.as_super();
        if let Ok(other_pt) = other.cast::<PromptTemplate>() {
            let ob = other_pt.borrow();
            let obase = ob.as_super();
            if base.template_format != obase.template_format {
                return Err(PyValueError::new_err(
                    "Cannot add templates of different formats",
                ));
            }
            let mut partial = PyDict::new(py);
            for (k, v) in base.partial_variables.bind(py).iter() {
                partial.set_item(k, v)?;
            }
            for (k, v) in obase.partial_variables.bind(py).iter() {
                if partial.contains(&k)? {
                    return Err(PyValueError::new_err(
                        "Cannot have same variable partialed twice.",
                    ));
                }
                partial.set_item(k, v)?;
            }
            let combined = format!("{}{}", me.template, ob.template);
            let d = PyDict::new(py);
            d.set_item("template", combined)?;
            d.set_item("template_format", &base.template_format)?;
            d.set_item("partial_variables", partial)?;
            d.set_item(
                "validate_template",
                base.validate_template && obase.validate_template,
            )?;
            let obj = slf.get_type().call((), Some(&d))?;
            return Ok(obj.unbind());
        }
        if let Ok(s) = other.cast::<PyString>() {
            let combined = format!("{}{}", me.template, s.to_str()?);
            let d = PyDict::new(py);
            d.set_item("template", combined)?;
            d.set_item("template_format", &base.template_format)?;
            d.set_item("partial_variables", base.partial_variables.bind(py))?;
            d.set_item("validate_template", base.validate_template)?;
            let obj = slf.get_type().call((), Some(&d))?;
            return Ok(obj.unbind());
        }
        Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "Unsupported operand type for +: {}",
            other.get_type().name()?
        )))
    }

    #[pyo3(signature = (html=false))]
    fn pretty_repr(self_: PyRef<'_, Self>, py: Python<'_>, html: bool) -> PyResult<String> {
        let _ = html;
        let base = self_.as_super();
        let d = PyDict::new(py);
        for v in &base.input_variables {
            d.set_item(v, format!("{{{v}}}"))?;
        }
        render_template(&self_.template, &base.template_format, &d)
    }

    fn pretty_print(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<()> {
        let s = Self::pretty_repr(self_, py, false)?;
        py.import("builtins")?.call_method1("print", (s,))?;
        Ok(())
    }

    fn __repr__(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<String> {
        let base = self_.as_super();
        let t = PyString::new(py, &self_.template).repr()?.to_string_lossy().to_string();
        Ok(format!(
            "PromptTemplate(input_variables={:?}, partial_variables={}, template={t}, template_format='{}', validate_template={})",
            base.input_variables,
            base.partial_variables.bind(py).repr()?,
            base.template_format,
            base.validate_template
        ))
    }

    fn __eq__(self_: PyRef<'_, Self>, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<PromptTemplate>() else {
            return Ok(false);
        };
        let base = self_.as_super();
        let ob = o.borrow();
        let obase = ob.as_super();
        Ok(self_.template == ob.template
            && base.template_format == obase.template_format
            && base.partial_variables.bind(py).eq(obase.partial_variables.bind(py))?)
    }

    fn save<'py>(self_: PyRef<'py, Self>, py: Python<'py>, file_path: &str) -> PyResult<()> {
        let base = self_.as_super();
        let d = PyDict::new(py);
        d.set_item("template", &self_.template)?;
        d.set_item("input_variables", &base.input_variables)?;
        let json = py.import("json")?;
        let content = json.call_method1("dumps", (&d,))?;
        let s = content.extract::<String>()?;
        std::fs::write(file_path, s)
            .map_err(|e| PyValueError::new_err(format!("Could not save prompt: {e}")))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Chat prompt templates
// ---------------------------------------------------------------------------

#[pyclass(extends = BasePromptTemplate, module = "fast_langchain.prompts")]
pub struct ChatPromptTemplate {
    pub messages: Py<PyList>,
}

fn convert_to_message_template(
    py: Python<'_>,
    item: &Bound<'_, PyAny>,
    template_format: &str,
) -> PyResult<Py<PyAny>> {
    let modu = py.import("fast_langchain.prompts")?;
    if item.is_instance_of::<BaseMessage>() {
        return Ok(item.clone().unbind());
    }
    if item.is_instance_of::<BaseMessagePromptTemplate>() {
        return Ok(item.clone().unbind());
    }
    if item.is_instance_of::<BasePromptTemplate>() {
        // BaseChatPromptTemplate / other prompt templates used as message template
        return Ok(item.clone().unbind());
    }
    if let Ok(s) = item.cast::<PyString>() {
        let cls = modu.getattr("HumanMessagePromptTemplate")?;
        let d = PyDict::new(py);
        d.set_item("template", s)?;
        d.set_item("template_format", template_format)?;
        return Ok(cls.call((), Some(&d))?.unbind());
    }
    if let Ok(d) = item.cast::<PyDict>() {
        if d.len() != 2 || !d.contains("role")? || !d.contains("content")? {
            return Err(PyValueError::new_err(format!(
                "Expected dict to have exact keys 'role' and 'content'. Got: {}",
                d.repr()?
            )));
        }
        let role = d.get_item("role")?.unwrap();
        let template = d.get_item("content")?.unwrap();
        return create_template_from_type(py, &role, &template, template_format);
    }
    if let Ok(tuple) = item.cast::<PyTuple>() {
        if tuple.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "Expected 2-tuple of (role, template), got {}",
                tuple.repr()?
            )));
        }
        let role = tuple.get_item(0)?;
        let template = tuple.get_item(1)?;
        return create_template_from_type(py, &role, &template, template_format);
    }
    if let Ok(list) = item.cast::<PyList>() {
        if list.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "Expected 2-tuple of (role, template), got {}",
                list.repr()?
            )));
        }
        let role = list.get_item(0)?;
        let template = list.get_item(1)?;
        return create_template_from_type(py, &role, &template, template_format);
    }
    if item.hasattr("format_messages")? {
        return Ok(item.clone().unbind());
    }
    Err(PyValueError::new_err(format!(
        "Unsupported message type: {}",
        item.get_type().name()?
    )))
}

fn create_template_from_type(
    py: Python<'_>,
    role: &Bound<'_, PyAny>,
    template: &Bound<'_, PyAny>,
    template_format: &str,
) -> PyResult<Py<PyAny>> {
    let modu = py.import("fast_langchain.prompts")?;
    let role_str: Option<String> = if let Ok(s) = role.cast::<PyString>() {
        Some(s.to_str()?.to_string())
    } else if role.is_instance_of::<PyType>() {
        let name = role.getattr("__name__")?.extract::<String>()?;
        Some(match name.as_str() {
            "HumanMessage" => "human".into(),
            "AIMessage" => "ai".into(),
            "SystemMessage" => "system".into(),
            "ChatMessage" => "chat".into(),
            "ToolMessage" => "tool".into(),
            "FunctionMessage" => "function".into(),
            _ => {
                let session = role.call0().ok();
                if let Some(s) = session {
                    s.getattr("type")
                        .and_then(|t| t.extract::<String>())
                        .unwrap_or_default()
                } else {
                    String::new()
                }
            }
        })
    } else {
        None
    };
    let role_str = role_str
        .ok_or_else(|| PyValueError::new_err("message type must be a string or class"))?;
    match role_str.as_str() {
        "human" | "user" => {
            let cls = modu.getattr("HumanMessagePromptTemplate")?;
            let d = PyDict::new(py);
            d.set_item("template", template)?;
            d.set_item("template_format", template_format)?;
            Ok(cls.call((), Some(&d))?.unbind())
        }
        "ai" | "assistant" => {
            let cls = modu.getattr("AIMessagePromptTemplate")?;
            let d = PyDict::new(py);
            d.set_item("template", template)?;
            d.set_item("template_format", template_format)?;
            Ok(cls.call((), Some(&d))?.unbind())
        }
        "system" | "developer" => {
            let cls = modu.getattr("SystemMessagePromptTemplate")?;
            let d = PyDict::new(py);
            d.set_item("template", template)?;
            d.set_item("template_format", template_format)?;
            Ok(cls.call((), Some(&d))?.unbind())
        }
        "placeholder" => {
            let cls = modu.getattr("MessagesPlaceholder")?;
            if let Ok(s) = template.cast::<PyString>() {
                let t = s.to_str()?;
                if !t.starts_with('{') || !t.ends_with('}') {
                    return Err(PyValueError::new_err(format!(
                        "Invalid placeholder template: {t}. Expected a variable name surrounded by curly braces."
                    )));
                }
                let var = &t[1..t.len() - 1];
                let d = PyDict::new(py);
                d.set_item("variable_name", var)?;
                d.set_item("optional", true)?;
                return Ok(cls.call((), Some(&d))?.unbind());
            }
            let items: Vec<Bound<'_, PyAny>> = template.try_iter()?.collect::<PyResult<_>>()?;
            if items.len() != 2 {
                return Err(PyValueError::new_err(
                    "Unexpected arguments for placeholder message type.",
                ));
            }
            let wrapped = items[0].extract::<String>()?;
            let is_optional = items[1].extract::<bool>()?;
            if !wrapped.starts_with('{') || !wrapped.ends_with('}') {
                return Err(PyValueError::new_err(format!(
                    "Invalid placeholder template: {wrapped}."
                )));
            }
            let var = &wrapped[1..wrapped.len() - 1];
            let d = PyDict::new(py);
            d.set_item("variable_name", var)?;
            d.set_item("optional", is_optional)?;
            Ok(cls.call((), Some(&d))?.unbind())
        }
        other => Err(PyValueError::new_err(format!(
            "Unexpected message type: {other}. Use one of 'human', 'user', 'ai', 'assistant', or 'system'."
        ))),
    }
}

fn compute_chat_input_variables(
    py: Python<'_>,
    messages: &Bound<'_, PyList>,
    partial: &Bound<'_, PyDict>,
) -> PyResult<Vec<String>> {
    let mut vars: BTreeSet<String> = BTreeSet::new();
    for m in messages.iter() {
        let iv = if m.is_instance_of::<BaseMessagePromptTemplate>() {
            m.getattr("input_variables")?
        } else if m.is_instance_of::<BasePromptTemplate>() {
            if m.is_instance_of::<ChatPromptTemplate>() {
                m.getattr("input_variables")?
            } else {
                m.getattr("input_variables")?
            }
        } else if m.hasattr("input_variables")? {
            m.getattr("input_variables")?
        } else {
            continue;
        };
        if let Ok(list) = iv.cast::<PyList>() {
            for v in list.iter() {
                if let Ok(s) = v.extract::<String>() {
                    vars.insert(s);
                }
            }
        } else if let Ok(list) = iv.cast::<PyTuple>() {
            for v in list.iter() {
                if let Ok(s) = v.extract::<String>() {
                    vars.insert(s);
                }
            }
        }
    }
    for k in partial.keys().iter() {
        if let Ok(ks) = k.extract::<String>() {
            vars.remove(&ks);
        }
    }
    Ok(vars.into_iter().collect())
}

fn prepare_chat_messages(
    py: Python<'_>,
    messages_obj: &Bound<'_, PyAny>,
    template_format: &str,
    partial: &Bound<'_, PyDict>,
) -> PyResult<Py<PyList>> {
    let out = PyList::empty(py);
    for m in messages_obj.try_iter()? {
        let m = m?;
        let conv = convert_to_message_template(py, &m, template_format)?;
        let conv_b = conv.bind(py);
        if conv_b.is_instance_of::<MessagesPlaceholder>() {
            let ph = conv_b.cast::<MessagesPlaceholder>()?;
            let base = ph.borrow();
            let _ = base;
            // Check optional via attribute (base methods)
            let optional: bool = conv_b.getattr("optional")?.extract().unwrap_or(false);
            if optional {
                let var: String = conv_b.getattr("variable_name")?.extract()?;
                if !partial.contains(&var)? {
                    partial.set_item(&var, PyList::empty(py))?;
                }
            }
        }
        out.append(conv)?;
    }
    Ok(out.unbind())
}

fn build_chat_template(
    py: Python<'_>,
    messages_obj: &Bound<'_, PyAny>,
    _input_variables: Option<&Bound<'_, PyAny>>,
    partial_variables: Option<&Bound<'_, PyAny>>,
    template_format: &str,
    _validate_template: bool,
    extra: Option<&Bound<'_, PyDict>>,
) -> PyResult<(BasePromptTemplate, Py<PyList>)> {
    let partial = match partial_variables {
        Some(p) if !p.is_none() => {
            let d = p
                .cast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("partial_variables must be a dict"))?;
            d.copy()?
        }
        _ => PyDict::new(py),
    };
    let messages = prepare_chat_messages(py, messages_obj, template_format, &partial)?;
    let input_vars = compute_chat_input_variables(py, messages.bind(py), &partial)?;
    let extra_dict = match extra {
        Some(d) => d.copy()?.unbind(),
        None => PyDict::new(py).unbind(),
    };
    let base = BasePromptTemplate {
        input_variables: input_vars,
        partial_variables: partial.unbind(),
        template_format: template_format.to_string(),
        validate_template: false,
        extra: extra_dict,
    };
    Ok((base, messages))
}

#[pymethods]
impl ChatPromptTemplate {
    #[new]
    #[pyo3(signature = (messages=None, input_variables=None, partial_variables=None, template_format="f-string", validate_template=false, **kwargs))]
    fn new(
        py: Python<'_>,
        messages: Option<&Bound<'_, PyAny>>,
        input_variables: Option<&Bound<'_, PyAny>>,
        partial_variables: Option<&Bound<'_, PyAny>>,
        template_format: &str,
        validate_template: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let messages = match messages {
            Some(m) => m,
            None => match kw_get(kwargs, "messages")? {
                Some(m) => {
                    // lifetime issue; owned bound needed
                    return Self::build_from_owned(
                        py,
                        m,
                        input_variables,
                        partial_variables,
                        template_format,
                        validate_template,
                        kwargs,
                    );
                }
                None => {
                    return Err(PyTypeError::new_err(
                        "ChatPromptTemplate requires 'messages'",
                    ))
                }
            },
        };
        let extra = extra_kwargs_to_dict(py, kwargs)?;
        let (base, msgs) = build_chat_template(
            py,
            messages,
            input_variables,
            partial_variables,
            template_format,
            validate_template,
            extra.as_ref(),
        )?;
        Ok(PyClassInitializer::from(base)
            .add_subclass(ChatPromptTemplate { messages: msgs }))
    }

    #[getter]
    fn messages<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        self.messages.bind(py).clone()
    }

    #[setter]
    fn set_messages(&mut self, value: Py<PyList>) {
        self.messages = value;
    }

    #[classmethod]
    #[pyo3(signature = (messages, template_format="f-string"))]
    fn from_messages(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        messages: &Bound<'_, PyAny>,
        template_format: &str,
    ) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("messages", messages)?;
        d.set_item("template_format", template_format)?;
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[classmethod]
    #[pyo3(signature = (template, **kwargs))]
    fn from_template(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        template: &str,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let pt_cls = py
            .import("fast_langchain.prompts")?
            .getattr("PromptTemplate")?;
        let pd = PyDict::new(py);
        pd.set_item("template", template)?;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                if k.extract::<String>().ok().as_deref() == Some("template_format") {
                    pd.set_item("template_format", v)?;
                }
            }
        }
        let pt = pt_cls.call((), Some(&pd))?;
        let hd = PyDict::new(py);
        hd.set_item("prompt", pt)?;
        let hcls = py
            .import("fast_langchain.prompts")?
            .getattr("HumanMessagePromptTemplate")?;
        let h = hcls.call((), Some(&hd))?;
        let msgs = PyList::new(py, [h])?;
        let d = PyDict::new(py);
        d.set_item("messages", msgs)?;
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[pyo3(signature = (**kwargs))]
    fn format_messages(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let merged = merge_partial_and_kwargs(py, &base.partial_variables, kwargs)?;
        let out = PyList::empty(py);
        for m in self_.messages.bind(py).iter() {
            if m.is_instance_of::<BaseMessage>() {
                out.append(m)?;
            } else if m.hasattr("format_messages")? {
                let res = m.call_method("format_messages", (), Some(merged.bind(py)))?;
                for item in res.try_iter()? {
                    out.append(item?)?;
                }
            } else if let Ok(list) = m.cast::<PyList>() {
                for item in list.iter() {
                    out.append(item)?;
                }
            } else {
                return Err(PyValueError::new_err(format!(
                    "Unexpected input: {}",
                    m.repr()?
                )));
            }
        }
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (**kwargs))]
    fn format(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<String> {
        let msgs = Self::format_messages(self_, py, kwargs)?;
        get_buffer_string(
            py,
            msgs.bind(py),
            "Human",
            "AI",
            "System",
            "Function",
            "Tool",
            "\n",
            "prefix",
        )
    }

    #[pyo3(signature = (**kwargs))]
    fn format_prompt(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let msgs = Self::format_messages(self_, py, kwargs)?;
        let mb = msgs.bind(py).cast::<PyList>()?;
        let list = PyList::new(py, mb.iter())?;
        let pv = Py::new(
            py,
            PyClassInitializer::from(PromptValue {}).add_subclass(ChatPromptValue {
                messages: list.unbind(),
            }),
        )?;
        Ok(pv.into_any())
    }

    #[pyo3(signature = (**kwargs))]
    fn aformat_messages<'py>(
        self_: PyRef<'py, Self>,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = Self::format_messages(self_, py, kwargs)?;
        crate::runnables::ready_future(py, res)
    }

    #[pyo3(signature = (**kwargs))]
    fn aformat<'py>(
        self_: PyRef<'py, Self>,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let s = Self::format(self_, py, kwargs)?;
        crate::runnables::ready_future(
            py,
            pyo3::IntoPyObjectExt::into_py_any(s, py)?,
        )
    }

    #[pyo3(signature = (**kwargs))]
    fn partial<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let borrow = slf.borrow();
        let base = borrow.as_super();
        let new_partial = PyDict::new(py);
        for (k, v) in base.partial_variables.bind(py).iter() {
            new_partial.set_item(k, v)?;
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                new_partial.set_item(k, v)?;
            }
        }
        let msgs = PyList::new(py, borrow.messages.bind(py).iter())?;
        let d = PyDict::new(py);
        d.set_item("messages", msgs)?;
        d.set_item("template_format", &base.template_format)?;
        d.set_item("partial_variables", new_partial)?;
        let obj = slf.get_type().call((), Some(&d))?;
        Ok(obj.unbind())
    }

    fn append<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        message: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let borrow = slf.borrow();
        let t = borrow.as_super().template_format.clone();
        let conv = convert_to_message_template(py, message, &t)?;
        borrow.messages.bind(py).append(conv)?;
        Ok(())
    }

    fn extend<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        messages: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let borrow = slf.borrow();
        let t = borrow.as_super().template_format.clone();
        for m in messages.try_iter()? {
            let conv = convert_to_message_template(py, &m?, &t)?;
            borrow.messages.bind(py).append(conv)?;
        }
        Ok(())
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.messages.bind(py).len()
    }

    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let borrow = slf.borrow();
        let msgs = borrow.messages.bind(py);
        if let Ok(i) = index.extract::<isize>() {
            let len = msgs.len() as isize;
            let i = if i < 0 { i + len } else { i };
            if i < 0 || i >= len {
                return Err(pyo3::exceptions::PyIndexError::new_err("index out of range"));
            }
            let m = msgs.get_item(i as usize)?;
            return Ok(m.unbind());
        }
        if let Ok(slice) = index.cast::<PySlice>() {
            let idxs = slice.indices(msgs.len() as isize)?;
            let out = PyList::empty(py);
            let mut idx = idxs.start;
            while (idxs.step > 0 && idx < idxs.stop) || (idxs.step < 0 && idx > idxs.stop) {
                out.append(msgs.get_item(idx as usize)?)?;
                idx += idxs.step;
            }
            let d = PyDict::new(py);
            d.set_item("messages", out)?;
            d.set_item("template_format", &borrow.as_super().template_format)?;
            let obj = slf.get_type().call((), Some(&d))?;
            return Ok(obj.unbind());
        }
        Err(PyTypeError::new_err("indices must be integers or slices"))
    }

    fn __iter__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Py<PyAny>> {
        let borrow = slf.borrow();
        let list = borrow.messages.bind(py).clone();
        Ok(list.call_method0("__iter__")?.unbind())
    }

    fn __add__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let me = slf.borrow();
        let base = me.as_super();
        let partial = PyDict::new(py);
        for (k, v) in base.partial_variables.bind(py).iter() {
            partial.set_item(k, v)?;
        }
        if other.hasattr("partial_variables")? {
            if let Ok(op) = other.getattr("partial_variables")?.cast::<PyDict>() {
                for (k, v) in op.iter() {
                    partial.set_item(k, v)?;
                }
            }
        }
        let new_messages = PyList::empty(py);
        for m in me.messages.bind(py).iter() {
            new_messages.append(m)?;
        }
        if other.is_instance_of::<ChatPromptTemplate>() {
            let ob = other.cast::<ChatPromptTemplate>()?;
            for m in ob.borrow().messages.bind(py).iter() {
                new_messages.append(m)?;
            }
        } else if other.is_instance_of::<BaseMessagePromptTemplate>()
            || other.is_instance_of::<BaseMessage>()
            || other.is_instance_of::<BasePromptTemplate>()
        {
            new_messages.append(other)?;
        } else if other.is_instance_of::<PyList>() || other.is_instance_of::<PyTuple>() {
            let cls = py
                .import("fast_langchain.prompts")?
                .getattr("ChatPromptTemplate")?;
            let d = PyDict::new(py);
            d.set_item("messages", other)?;
            let tmp = cls.call((), Some(&d))?;
            let tb = tmp.cast::<ChatPromptTemplate>()?;
            for m in tb.borrow().messages.bind(py).iter() {
                new_messages.append(m)?;
            }
        } else if let Ok(s) = other.cast::<PyString>() {
            let hcls = py
                .import("fast_langchain.prompts")?
                .getattr("HumanMessagePromptTemplate")?;
            let d = PyDict::new(py);
            d.set_item("template", s)?;
            d.set_item("template_format", &base.template_format)?;
            new_messages.append(hcls.call((), Some(&d))?)?;
        } else {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                "Unsupported operand type for +: {}",
                other.get_type().name()?
            )));
        }
        let d = PyDict::new(py);
        d.set_item("messages", new_messages)?;
        d.set_item("template_format", &base.template_format)?;
        d.set_item("partial_variables", partial)?;
        let obj = slf.get_type().call((), Some(&d))?;
        Ok(obj.unbind())
    }

    #[pyo3(signature = (html=false))]
    fn pretty_repr(&self, py: Python<'_>, html: bool) -> PyResult<String> {
        let mut parts = Vec::new();
        for m in self.messages.bind(py).iter() {
            if m.hasattr("pretty_repr")? {
                let r = m.call_method1("pretty_repr", (html,))?;
                parts.push(r.extract::<String>()?);
            } else {
                parts.push(m.str()?.to_string_lossy().to_string());
            }
        }
        Ok(parts.join("\n\n"))
    }

    fn pretty_print(&self, py: Python<'_>) -> PyResult<()> {
        let s = self.pretty_repr(py, false)?;
        py.import("builtins")?.call_method1("print", (s,))?;
        Ok(())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let msgs = self.messages.bind(py).repr()?.to_string_lossy().to_string();
        Ok(format!("ChatPromptTemplate(messages={msgs})"))
    }
}

impl ChatPromptTemplate {
    fn build_from_owned(
        py: Python<'_>,
        messages: Bound<'_, PyAny>,
        input_variables: Option<&Bound<'_, PyAny>>,
        partial_variables: Option<&Bound<'_, PyAny>>,
        template_format: &str,
        validate_template: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let extra = extra_kwargs_to_dict(py, kwargs)?;
        let (base, msgs) = build_chat_template(
            py,
            &messages,
            input_variables,
            partial_variables,
            template_format,
            validate_template,
            extra.as_ref(),
        )?;
        Ok(PyClassInitializer::from(base)
            .add_subclass(ChatPromptTemplate { messages: msgs }))
    }

    fn format_messages_for(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let base = self_.as_super();
        let merged = merge_partial_and_kwargs(py, &base.partial_variables, kwargs)?;
        let mut out = Vec::new();
        for m in self_.messages.bind(py).iter() {
            if m.is_instance_of::<BaseMessage>() {
                out.push(m.unbind());
            } else if m.hasattr("format_messages")? {
                let res = m.call_method("format_messages", (), Some(merged.bind(py)))?;
                for item in res.try_iter()? {
                    out.push(item?.unbind());
                }
            } else if let Ok(list) = m.cast::<PyList>() {
                for item in list.iter() {
                    out.push(item.unbind());
                }
            } else {
                return Err(PyValueError::new_err(format!(
                    "Unexpected input: {}",
                    m.repr()?
                )));
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// BaseMessagePromptTemplate & subclasses
// ---------------------------------------------------------------------------

#[pyclass(subclass, module = "fast_langchain.prompts")]
pub struct BaseMessagePromptTemplate {
    pub msg_kind: String,
    pub template: Option<String>,
    pub partial_variables: Py<PyDict>,
    pub template_format: String,
    pub additional_kwargs: Py<PyDict>,
    pub role: Option<String>,
    pub variable_name: Option<String>,
    pub optional: bool,
    pub n_messages: Option<usize>,
    pub extra: Py<PyDict>,
}

#[pyclass(extends = BaseMessagePromptTemplate, module = "fast_langchain.prompts")]
pub struct MessagesPlaceholder {}

#[pyclass(extends = BaseMessagePromptTemplate, module = "fast_langchain.prompts")]
pub struct HumanMessagePromptTemplate {}

#[pyclass(extends = BaseMessagePromptTemplate, module = "fast_langchain.prompts")]
pub struct AIMessagePromptTemplate {}

#[pyclass(extends = BaseMessagePromptTemplate, module = "fast_langchain.prompts")]
pub struct SystemMessagePromptTemplate {}

#[pyclass(extends = BaseMessagePromptTemplate, module = "fast_langchain.prompts")]
pub struct ChatMessagePromptTemplate {}

fn base_msg_template(
    py: Python<'_>,
    kind: &str,
    template: Option<String>,
    partial_variables: Option<&Bound<'_, PyAny>>,
    template_format: &str,
    additional_kwargs: Option<&Bound<'_, PyAny>>,
    role: Option<String>,
    variable_name: Option<String>,
    optional: bool,
    n_messages: Option<usize>,
) -> PyResult<BaseMessagePromptTemplate> {
    let partial = dict_or_empty(py, partial_variables)?;
    let add = dict_or_empty(py, additional_kwargs)?;
    Ok(BaseMessagePromptTemplate {
        msg_kind: kind.to_string(),
        template,
        partial_variables: partial,
        template_format: template_format.to_string(),
        additional_kwargs: add,
        role,
        variable_name,
        optional,
        n_messages,
        extra: PyDict::new(py).unbind(),
    })
}

fn parse_prompt_arg(
    py: Python<'_>,
    prompt: Option<&Bound<'_, PyAny>>,
    template: Option<&Bound<'_, PyAny>>,
    template_format: Option<&str>,
    partial_variables: Option<&Bound<'_, PyAny>>,
) -> PyResult<(String, String, Option<Py<PyDict>>)> {
    // returns template string, template_format, partial variables override
    if let Some(p) = prompt {
        if !p.is_none() {
            let tmpl: String = p
                .getattr("template")?
                .extract()
                .map_err(|_| PyTypeError::new_err("prompt must be a PromptTemplate"))?;
            let fmt: String = p
                .getattr("template_format")
                .and_then(|v| v.extract::<String>())
                .unwrap_or_else(|_| "f-string".to_string());
            let pv: Option<Py<PyDict>> = p
                .getattr("partial_variables")
                .ok()
                .and_then(|v| v.cast::<PyDict>().ok().map(|d| d.clone().unbind()));
            let fmt = template_format.unwrap_or(&fmt).to_string();
            return Ok((tmpl, fmt, pv));
        }
    }
    if let Some(t) = template {
        if !t.is_none() {
            let tmpl = t
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err("template must be a string"))?;
            let pv = match partial_variables {
                Some(p) if !p.is_none() => {
                    let d = p.cast::<PyDict>()?;
                    Some(d.copy()?.unbind())
                }
                _ => None,
            };
            let fmt = template_format.unwrap_or("f-string").to_string();
            return Ok((tmpl, fmt, pv));
        }
    }
    let _ = py;
    Err(PyValueError::new_err("template is required"))
}

#[pymethods]
impl MessagesPlaceholder {
    #[new]
    #[pyo3(signature = (variable_name, optional=false, n_messages=None, **kwargs))]
    fn new(
        py: Python<'_>,
        variable_name: &str,
        optional: bool,
        n_messages: Option<usize>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let _ = kwargs;
        let base = base_msg_template(
            py,
            "placeholder",
            None,
            None,
            "f-string",
            None,
            None,
            Some(variable_name.to_string()),
            optional,
            n_messages,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(MessagesPlaceholder {}))
    }
}

fn message_template_new(
    py: Python<'_>,
    kind: &str,
    prompt: Option<&Bound<'_, PyAny>>,
    template: Option<&Bound<'_, PyAny>>,
    template_format: Option<&str>,
    partial_variables: Option<&Bound<'_, PyAny>>,
    role: Option<String>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<BaseMessagePromptTemplate> {
    let (tmpl, fmt, pv_from_prompt) =
        parse_prompt_arg(py, prompt, template, template_format, partial_variables)?;
    let mut pv = pv_from_prompt;
    if let Some(p) = partial_variables {
        if !p.is_none() {
            let d = p.cast::<PyDict>()?;
            match pv.as_mut() {
                Some(existing) => {
                    let merged = existing.bind(py).copy()?;
                    for (k, v) in d.iter() {
                        merged.set_item(k, v)?;
                    }
                    pv = Some(merged.unbind());
                }
                None => pv = Some(d.copy()?.unbind()),
            }
        }
    }
    let mut add_kw: Option<&Bound<'_, PyAny>> = None;
    let mut role_val = role;
    if let Some(kw) = kwargs {
        let add = kw.get_item("additional_kwargs")?;
        if add.is_some() {
            let add_b = add.unwrap();
            let add_dict = dict_or_empty(py, Some(&add_b))?;
            add_kw = None;
            // stored below manually
            let base = base_msg_template(
                py,
                kind,
                Some(tmpl),
                pv.as_ref().map(|d| d.bind(py).as_any()),
                &fmt,
                Some(add_dict.bind(py).as_any()),
                role_val.clone(),
                None,
                false,
                None,
            )?;
            return Ok(base);
        }
        if role_val.is_none() {
            if let Some(r) = kw.get_item("role")? {
                role_val = r.extract::<String>().ok();
            } else if let Some(r) = kw.get_item("role_name")? {
                role_val = r.extract::<String>().ok();
            }
        }
    }
    let base = base_msg_template(
        py,
        kind,
        Some(tmpl),
        pv.as_ref().map(|d| d.bind(py).as_any()),
        &fmt,
        add_kw,
        role_val,
        None,
        false,
        None,
    )?;
    Ok(base)
}

#[pymethods]
impl HumanMessagePromptTemplate {
    #[new]
    #[pyo3(signature = (prompt=None, *, template=None, template_format=None, partial_variables=None, **kwargs))]
    fn new(
        py: Python<'_>,
        prompt: Option<&Bound<'_, PyAny>>,
        template: Option<&Bound<'_, PyAny>>,
        template_format: Option<&str>,
        partial_variables: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = message_template_new(
            py,
            "human",
            prompt,
            template,
            template_format,
            partial_variables,
            None,
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(HumanMessagePromptTemplate {}))
    }
}

#[pymethods]
impl AIMessagePromptTemplate {
    #[new]
    #[pyo3(signature = (prompt=None, *, template=None, template_format=None, partial_variables=None, **kwargs))]
    fn new(
        py: Python<'_>,
        prompt: Option<&Bound<'_, PyAny>>,
        template: Option<&Bound<'_, PyAny>>,
        template_format: Option<&str>,
        partial_variables: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = message_template_new(
            py,
            "ai",
            prompt,
            template,
            template_format,
            partial_variables,
            None,
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(AIMessagePromptTemplate {}))
    }
}

#[pymethods]
impl SystemMessagePromptTemplate {
    #[new]
    #[pyo3(signature = (prompt=None, *, template=None, template_format=None, partial_variables=None, **kwargs))]
    fn new(
        py: Python<'_>,
        prompt: Option<&Bound<'_, PyAny>>,
        template: Option<&Bound<'_, PyAny>>,
        template_format: Option<&str>,
        partial_variables: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = message_template_new(
            py,
            "system",
            prompt,
            template,
            template_format,
            partial_variables,
            None,
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(SystemMessagePromptTemplate {}))
    }
}

#[pymethods]
impl ChatMessagePromptTemplate {
    #[new]
    #[pyo3(signature = (prompt=None, *, template=None, template_format=None, partial_variables=None, role=None, role_name=None, **kwargs))]
    fn new(
        py: Python<'_>,
        prompt: Option<&Bound<'_, PyAny>>,
        template: Option<&Bound<'_, PyAny>>,
        template_format: Option<&str>,
        partial_variables: Option<&Bound<'_, PyAny>>,
        role: Option<&str>,
        role_name: Option<&str>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let r = role.or(role_name).map(|s| s.to_string()).ok_or_else(|| {
            PyValueError::new_err("ChatMessagePromptTemplate requires 'role'")
        })?;
        let base = message_template_new(
            py,
            "chat",
            prompt,
            template,
            template_format,
            partial_variables,
            Some(r),
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(ChatMessagePromptTemplate {}))
    }
}

#[pymethods]
impl BaseMessagePromptTemplate {
    #[getter]
    fn prompt(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cls = py
            .import("fast_langchain.prompts")?
            .getattr("PromptTemplate")?;
        let d = PyDict::new(py);
        d.set_item("template", self.template.clone().unwrap_or_default())?;
        d.set_item("template_format", &self.template_format)?;
        d.set_item("partial_variables", self.partial_variables.bind(py))?;
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[getter]
    fn template(&self) -> Option<String> {
        self.template.clone()
    }

    #[getter]
    fn template_format(&self) -> String {
        self.template_format.clone()
    }

    #[getter]
    fn role(&self) -> Option<String> {
        self.role.clone()
    }

    #[getter]
    fn role_name(&self) -> Option<String> {
        self.role.clone()
    }

    #[getter]
    fn variable_name(&self) -> Option<String> {
        self.variable_name.clone()
    }

    #[getter]
    fn optional(&self) -> bool {
        self.optional
    }

    #[getter]
    fn n_messages(&self) -> Option<usize> {
        self.n_messages
    }

    #[getter]
    fn additional_kwargs<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.additional_kwargs.bind(py).clone()
    }

    #[getter]
    fn input_variables(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        if self.msg_kind == "placeholder" {
            if self.optional {
                return Ok(PyList::empty(py).unbind());
            }
            if let Some(v) = &self.variable_name {
                return list_from_strs(py, &[v.clone()]);
            }
            return Ok(PyList::empty(py).unbind());
        }
        let tmpl = self.template.clone().unwrap_or_default();
        let mut vars = extract_variables(py, &tmpl, &self.template_format)?;
        let partial = self.partial_variables.bind(py);
        vars.retain(|v| !partial.contains(v).unwrap_or(false));
        vars.sort();
        list_from_strs(py, &vars)
    }

    #[pyo3(signature = (**kwargs))]
    fn format_messages(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let merged = merge_partial_and_kwargs(py, &self.partial_variables, kwargs)?;
        let out = PyList::empty(py);
        if self.msg_kind == "placeholder" {
            let var = self
                .variable_name
                .clone()
                .ok_or_else(|| PyValueError::new_err("placeholder missing variable_name"))?;
            let val = merged.bind(py).get_item(&var)?;
            let val = match val {
                Some(v) => v,
                None => {
                    if self.optional {
                        return Ok(out.unbind().into_any());
                    }
                    return Err(PyKeyError::new_err(var));
                }
            };
            if !val.is_instance_of::<PyList>() {
                return Err(PyValueError::new_err(format!(
                    "variable {var} should be a list of base messages, got {} of type {}",
                    val,
                    val.get_type().name()?
                )));
            }
            let mut msgs = convert_to_messages_bound(py, &val)?;
            if let Some(n) = self.n_messages {
                if msgs.len() > n {
                    msgs = msgs.split_off(msgs.len() - n);
                }
            }
            for m in msgs {
                out.append(m.bind(py).clone())?;
            }
            return Ok(out.unbind().into_any());
        }
        let tmpl = self.template.clone().unwrap_or_default();
        let text = render_template(&tmpl, &self.template_format, merged.bind(py))?;
        let msg_kind = self.msg_kind.clone();
        let mut kw = PyDict::new(py);
        if !self.additional_kwargs.bind(py).is_empty() {
            kw.set_item("additional_kwargs", self.additional_kwargs.bind(py))?;
        }
        if msg_kind == "chat" {
            kw.set_item("role", self.role.clone().unwrap_or_default())?;
            let msg_type = "chat";
            let m = crate::messages::create_message_by_type(
                py,
                msg_type,
                Some(PyString::new(py, &text).as_any()),
                Some(&kw),
            )?;
            out.append(m.bind(py).clone())?;
        } else {
            let content = PyString::new(py, &text);
            let m = crate::messages::create_message_by_type(
                py,
                &msg_kind,
                Some(content.as_any()),
                Some(&kw),
            )?;
            out.append(m.bind(py).clone())?;
        }
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (**kwargs))]
    fn format(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let res = self.format_messages(py, kwargs)?;
        let list = res.bind(py).cast::<PyList>()?;
        if list.is_empty() {
            return Err(PyValueError::new_err("no message produced"));
        }
        Ok(list.get_item(0)?.unbind())
    }

    #[pyo3(signature = (**kwargs))]
    fn aformat_messages<'py>(
        &self,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.format_messages(py, kwargs)?;
        crate::runnables::ready_future(py, res)
    }

    #[pyo3(signature = (**kwargs))]
    fn aformat<'py>(
        &self,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.format(py, kwargs)?;
        crate::runnables::ready_future(py, res)
    }

    #[pyo3(signature = (**kwargs))]
    fn ainvoke<'py>(
        &self,
        py: Python<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.format_messages(py, kwargs)?;
        crate::runnables::ready_future(py, res)
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn invoke(
        &self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (config, kwargs);
        let d = input_to_dict(py, input)?;
        self.format_messages(py, Some(d.bind(py)))
    }

    #[classmethod]
    #[pyo3(signature = (template, template_format="f-string", partial_variables=None, **kwargs))]
    fn from_template(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        template: &str,
        template_format: &str,
        partial_variables: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("template", template)?;
        d.set_item("template_format", template_format)?;
        if let Some(p) = partial_variables {
            d.set_item("partial_variables", p)?;
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[classmethod]
    #[pyo3(signature = (template_file, **kwargs))]
    fn from_template_file(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        template_file: &Bound<'_, PyAny>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let path = template_file.str()?.to_string_lossy().to_string();
        let content = std::fs::read_to_string(&path)
            .map_err(|e| PyValueError::new_err(format!("Could not read {path}: {e}")))?;
        let d = PyDict::new(py);
        d.set_item("template", content)?;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[pyo3(signature = (html=false))]
    fn pretty_repr(&self, html: bool) -> String {
        let _ = html;
        match self.msg_kind.as_str() {
            "placeholder" => {
                let title = crate::messages::get_msg_title_repr("Messages Placeholder");
                format!("{title}\n\n{{{}}}", self.variable_name.clone().unwrap_or_default())
            }
            kind => {
                let title_word = match kind {
                    "human" => "Human Message",
                    "ai" => "AI Message",
                    "system" => "System Message",
                    "chat" => "Chat Message",
                    other => other,
                };
                let title = crate::messages::get_msg_title_repr(title_word);
                format!("{title}\n\n{}", self.template.clone().unwrap_or_default())
            }
        }
    }

    fn pretty_print(&self, py: Python<'_>) -> PyResult<()> {
        let s = self.pretty_repr(false);
        py.import("builtins")?.call_method1("print", (s,))?;
        Ok(())
    }

    fn __add__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let cls = py
            .import("fast_langchain.prompts")?
            .getattr("ChatPromptTemplate")?;
        let d = PyDict::new(py);
        d.set_item("messages", PyList::new(py, [slf.clone()])?)?;
        let prompt = cls.call((), Some(&d))?;
        prompt.call_method1("__add__", (other,)).map(|o| o.unbind())
    }
}

// ---------------------------------------------------------------------------
// add_message_to_prompt / internal helpers used by messages module
// ---------------------------------------------------------------------------

pub fn add_message_to_prompt(
    py: Python<'_>,
    message: Bound<'_, PyAny>,
    other: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cls = py
        .import("fast_langchain.prompts")?
        .getattr("ChatPromptTemplate")?;
    let d = PyDict::new(py);
    d.set_item("messages", PyList::new(py, [message])?)?;
    let prompt = cls.call((), Some(&d))?;
    prompt.call_method1("__add__", (other,)).map(|o| o.unbind())
}

pub fn make_chat_prompt_template(
    py: Python<'_>,
    messages: &Bound<'_, PyAny>,
    template_format: &str,
) -> PyResult<Py<PyAny>> {
    let cls = py
        .import("fast_langchain.prompts")?
        .getattr("ChatPromptTemplate")?;
    let d = PyDict::new(py);
    d.set_item("messages", messages)?;
    d.set_item("template_format", template_format)?;
    Ok(cls.call((), Some(&d))?.unbind())
}

#[pyfunction]
pub fn get_template_variables(
    py: Python<'_>,
    template: &str,
    template_format: &str,
) -> PyResult<Vec<String>> {
    extract_variables(py, template, template_format)
}

#[pyfunction]
pub fn format_document_py(
    py: Python<'_>,
    doc: &Bound<'_, PyAny>,
    prompt: &Bound<'_, PyAny>,
) -> PyResult<String> {
    format_document(py, doc, prompt)
}

#[pyfunction]
pub fn aformat_document<'py>(
    py: Python<'py>,
    doc: &Bound<'py, PyAny>,
    prompt: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let s = format_document(py, doc, prompt)?;
    crate::runnables::ready_future(py, pyo3::IntoPyObjectExt::into_py_any(s, py)?)
}

#[pyfunction]
pub fn jinja2_formatter(
    py: Python<'_>,
    template: &str,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    let d = match kwargs {
        Some(k) => k.clone(),
        None => PyDict::new(py),
    };
    render_jinja2(py, template, &d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BasePromptTemplate>()?;
    m.add_class::<PromptTemplate>()?;
    m.add_class::<ChatPromptTemplate>()?;
    m.add_class::<BaseMessagePromptTemplate>()?;
    m.add_class::<MessagesPlaceholder>()?;
    m.add_class::<HumanMessagePromptTemplate>()?;
    m.add_class::<AIMessagePromptTemplate>()?;
    m.add_class::<SystemMessagePromptTemplate>()?;
    m.add_class::<ChatMessagePromptTemplate>()?;
    m.add_function(wrap_pyfunction!(get_template_variables, m)?)?;
    m.add_function(wrap_pyfunction!(format_document_py, m)?)?;
    m.add_function(wrap_pyfunction!(aformat_document, m)?)?;
    m.add_function(wrap_pyfunction!(jinja2_formatter, m)?)?;
    m.add_function(wrap_pyfunction!(aformat_document, m)?)?;
    Ok(())
}

// unused helper to avoid warnings
fn _unused(py: Python<'_>, b: &Bound<'_, PyAny>) -> PyResult<()> {
    let _ = (py, b, convert_one_message, callable_or_value);
    Ok(())
}
