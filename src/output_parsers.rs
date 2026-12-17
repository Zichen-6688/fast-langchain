use regex::Regex;
use serde_json::Value;

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyBool, PyDict, PyList, PyListMethods, PyString, PyStringMethods};

use crate::exceptions::OutputParserException;
use crate::messages::BaseMessage;
use crate::runnables::{pipe, ready_future, ror_pipe, RustStream};

const JSON_FORMAT_INSTRUCTIONS: &str = "STRICT OUTPUT FORMAT:
- Return only the JSON value that conforms to the schema. Do not include any additional text, explanations, headings, or separators.
- Do not wrap the JSON in Markdown or code fences (no ``` or ```json).
- Do not prepend or append any text (e.g., do not write \"Here is the JSON:\").
- The response must be a single top-level JSON value exactly as required by the schema (object/array/etc.), with no trailing commas or comments.

The output should be formatted as a JSON instance that conforms to the JSON schema below.

As an example, for the schema {\"properties\": {\"foo\": {\"title\": \"Foo\", \"description\": \"a list of strings\", \"type\": \"array\", \"items\": {\"type\": \"string\"}}}, \"required\": [\"foo\"]} the object {\"foo\": [\"bar\", \"baz\"]} is a well-formatted instance of the schema. The object {\"properties\": {\"foo\": [\"bar\", \"baz\"]}} is not well-formatted.

Here is the output schema (shown in a code block for readability only — do not include any backticks or Markdown in your output):
```
{schema}
```";

const PYDANTIC_FORMAT_INSTRUCTIONS: &str = "The output should be formatted as a JSON instance that conforms to the JSON schema below.

As an example, for the schema {\"properties\": {\"foo\": {\"title\": \"Foo\", \"description\": \"a list of strings\", \"type\": \"array\", \"items\": {\"type\": \"string\"}}}, \"required\": [\"foo\"]}
the object {\"foo\": [\"bar\", \"baz\"]} is a well-formatted instance of the schema. The object {\"properties\": {\"foo\": [\"bar\", \"baz\"]}} is not well-formatted.

Here is the output schema:
```
{schema}
```";

#[pyclass(subclass, module = "fast_langchain.output_parsers")]
pub struct BaseOutputParser {
    kind: String,
    pydantic_object: Option<Py<PyAny>>,
    true_val: String,
    false_val: String,
}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct StrOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct JsonOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct SimpleJsonOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct CommaSeparatedListOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct NumberedListOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct MarkdownListOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct BooleanOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct PydanticOutputParser {}

#[pyclass(extends = BaseOutputParser, module = "fast_langchain.output_parsers")]
pub struct ListOutputParser {}

impl BaseOutputParser {
    fn simple(kind: &str) -> Self {
        BaseOutputParser {
            kind: kind.to_string(),
            pydantic_object: None,
            true_val: "YES".to_string(),
            false_val: "NO".to_string(),
        }
    }

    fn input_text(&self, py: Python<'_>, input: &Bound<'_, PyAny>) -> PyResult<String> {
        let _ = self;
        if let Ok(s) = input.cast::<PyString>() {
            return Ok(s.to_str()?.to_string());
        }
        if input.is_instance_of::<BaseMessage>() {
            if let Ok(t) = input.getattr("text") {
                if let Ok(s) = t.extract::<String>() {
                    return Ok(s);
                }
            }
            if let Ok(c) = input.getattr("content") {
                if let Ok(s) = c.extract::<String>() {
                    return Ok(s);
                }
            }
        }
        if input.hasattr("to_string")? {
            let v = input.call_method0("to_string")?;
            if let Ok(s) = v.extract::<String>() {
                return Ok(s);
            }
        }
        if input.hasattr("to_messages")? {
            let msgs = input.call_method0("to_messages")?;
            return crate::messages::get_buffer_string(
                py,
                &msgs,
                "Human",
                "AI",
                "System",
                "Function",
                "Tool",
                "\n",
                "prefix",
            );
        }
        if input.hasattr("text")? {
            if let Ok(s) = input.getattr("text")?.extract::<String>() {
                return Ok(s);
            }
        }
        Err(PyTypeError::new_err(format!(
            "Expected str or BaseMessage input, got {}",
            input.get_type().name()?
        )))
    }

    fn parse_text(&self, py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
        match self.kind.as_str() {
            "str" => Ok(PyString::new(py, text).into_any().unbind()),
            "json" => parse_json_value(py, text),
            "pydantic" => {
                let value = parse_json_value(py, text)?;
                self.validate_pydantic(py, value, text)
            }
            "comma" => {
                let out = PyList::empty(py);
                for part in split_csv(text) {
                    out.append(part)?;
                }
                Ok(out.unbind().into_any())
            }
            "numbered" => {
                let re = Regex::new(r"\d+\.\s([^\n]+)").unwrap();
                let out = PyList::empty(py);
                for cap in re.captures_iter(text) {
                    if let Some(m) = cap.get(1) {
                        out.append(m.as_str())?;
                    }
                }
                Ok(out.unbind().into_any())
            }
            "markdown" => {
                let re = Regex::new(r"(?m)^\s*[-*]\s([^\n]+)$").unwrap();
                let out = PyList::empty(py);
                for cap in re.captures_iter(text) {
                    if let Some(m) = cap.get(1) {
                        out.append(m.as_str())?;
                    }
                }
                Ok(out.unbind().into_any())
            }
            "boolean" => {
                let cleaned = text.trim().to_uppercase();
                let t = self.true_val.trim().to_uppercase();
                let f = self.false_val.trim().to_uppercase();
                if cleaned != t && cleaned != f {
                    return Err(OutputParserException::new_err(format!(
                        "BooleanOutputParser expected output value to either be {} or {} (case-insensitive). Received {}.",
                        self.true_val, self.false_val, cleaned
                    )));
                }
                Ok(PyBool::new(py, cleaned == t)
                    .to_owned()
                    .into_any()
                    .unbind())
            }
            "list" => Err(PyNotImplementedError::new_err("parse is not implemented")),
            _ => Err(PyValueError::new_err("Unknown parser kind")),
        }
    }

    fn validate_pydantic(
        &self,
        py: Python<'_>,
        value: Py<PyAny>,
        raw_text: &str,
    ) -> PyResult<Py<PyAny>> {
        let Some(cls) = &self.pydantic_object else {
            return Ok(value);
        };
        let cls_b = cls.bind(py);
        let attempt = if cls_b.hasattr("model_validate")? {
            cls_b.call_method1("model_validate", (value.bind(py),))
        } else if cls_b.hasattr("parse_obj")? {
            cls_b.call_method1("parse_obj", (value.bind(py),))
        } else {
            Err(PyTypeError::new_err("pydantic_object must be a Pydantic model class"))
        };
        match attempt {
            Ok(v) => Ok(v.unbind()),
            Err(e) => {
                let name = cls_b
                    .getattr("__name__")
                    .ok()
                    .and_then(|n| n.extract::<String>().ok())
                    .unwrap_or_else(|| "Model".to_string());
                Err(OutputParserException::new_err(format!(
                    "Failed to parse {name} from completion {raw_text}. Got: {e}"
                )))
            }
        }
    }

    fn format_instructions(&self, py: Python<'_>) -> PyResult<String> {
        match self.kind.as_str() {
            "json" | "pydantic" => {
                let Some(cls) = &self.pydantic_object else {
                    if self.kind == "json" {
                        return Ok("Return a JSON object.".to_string());
                    }
                    return Err(PyValueError::new_err("pydantic_object is required"));
                };
                let cls_b = cls.bind(py);
                let schema = if cls_b.hasattr("model_json_schema")? {
                    cls_b.call_method0("model_json_schema")?
                } else if cls_b.hasattr("schema")? {
                    cls_b.call_method0("schema")?
                } else {
                    return Err(PyTypeError::new_err(
                        "pydantic_object must be a Pydantic model class",
                    ));
                };
                let schema_dict = schema.cast::<PyDict>()?;
                let reduced = schema_dict.copy()?;
                reduced.del_item("title").ok();
                reduced.del_item("type").ok();
                let json = py.import("json")?;
                let kw = PyDict::new(py);
                kw.set_item("ensure_ascii", false)?;
                let schema_str = json
                    .call_method("dumps", (reduced,), Some(&kw))?
                    .extract::<String>()?;
                let template = if self.kind == "pydantic" {
                    PYDANTIC_FORMAT_INSTRUCTIONS
                } else {
                    JSON_FORMAT_INSTRUCTIONS
                };
                Ok(template.replace("{schema}", &schema_str))
            }
            "comma" => Ok(
                "Your response should be a list of comma separated values, eg: `foo, bar, baz` or `foo,bar,baz`"
                    .to_string(),
            ),
            "numbered" => Ok(
                "Your response should be a numbered list with each item on a new line. For example: \n\n1. foo\n\n2. bar\n\n3. baz"
                    .to_string(),
            ),
            "markdown" => Ok(
                "Your response should be a markdown list, eg: `- foo\n- bar\n- baz`".to_string(),
            ),
            _ => Err(PyNotImplementedError::new_err(
                "get_format_instructions is not implemented for this parser",
            )),
        }
    }

    fn parser_type(&self) -> &'static str {
        match self.kind.as_str() {
            "str" => "default",
            "json" => "simple_json_output_parser",
            "pydantic" => "pydantic",
            "comma" => "comma-separated-list",
            "numbered" => "numbered-list",
            "markdown" => "markdown-list",
            "boolean" => "boolean_output_parser",
            _ => "list",
        }
    }
}

fn split_csv(text: &str) -> Vec<String> {
    // Handle simple quoted CSV fields and fall back to comma split.
    if !text.contains('"') {
        return text
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() || false)
            .collect();
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if c == ',' && !in_quotes {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    out.push(cur.trim().to_string());
    out
}

fn parse_json_value(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    let cleaned = strip_code_fence(text.trim());
    let value: Value = serde_json::from_str(cleaned).map_err(|e| {
        OutputParserException::new_err(format!("Invalid json output: {}\n{e}", text.trim()))
    })?;
    Ok(json_value_to_py(py, &value))
}

fn strip_code_fence(text: &str) -> &str {
    let mut s = text.trim();
    if let Some(rest) = s.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        let rest = rest.strip_prefix('\n').unwrap_or(rest);
        if let Some(end) = rest.rfind("```") {
            s = rest[..end].trim();
        } else {
            s = rest.trim();
        }
    }
    s
}

fn json_value_to_py(py: Python<'_>, value: &Value) -> Py<PyAny> {
    match value {
        Value::Null => py.None(),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any().unbind(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py).unwrap().into_any().unbind()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py).unwrap().into_any().unbind()
            } else if let Some(f) = n.as_f64() {
                f.into_pyobject(py).unwrap().into_any().unbind()
            } else {
                py.None()
            }
        }
        Value::String(s) => PyString::new(py, s).into_any().unbind(),
        Value::Array(items) => {
            let out = PyList::empty(py);
            for item in items {
                let _ = out.append(json_value_to_py(py, item));
            }
            out.unbind().into_any()
        }
        Value::Object(map) => {
            let out = PyDict::new(py);
            for (k, v) in map {
                let _ = out.set_item(k, json_value_to_py(py, v));
            }
            out.unbind().into_any()
        }
    }
}

use pyo3::IntoPyObjectExt;

macro_rules! simple_parser_new {
    ($cls:ty, $kind:expr) => {
        #[pymethods]
        impl $cls {
            #[new]
            fn new() -> PyClassInitializer<Self> {
                PyClassInitializer::from(BaseOutputParser::simple($kind)).add_subclass(Self {})
            }
        }
    };
}

simple_parser_new!(StrOutputParser, "str");
simple_parser_new!(SimpleJsonOutputParser, "json");
simple_parser_new!(CommaSeparatedListOutputParser, "comma");
simple_parser_new!(NumberedListOutputParser, "numbered");
simple_parser_new!(MarkdownListOutputParser, "markdown");
simple_parser_new!(ListOutputParser, "list");

#[pymethods]
impl JsonOutputParser {
    #[new]
    #[pyo3(signature = (pydantic_object=None))]
    fn new(pydantic_object: Option<Py<PyAny>>) -> PyClassInitializer<Self> {
        let mut base = BaseOutputParser::simple("json");
        base.pydantic_object = pydantic_object;
        PyClassInitializer::from(base).add_subclass(JsonOutputParser {})
    }
}

#[pymethods]
impl BooleanOutputParser {
    #[new]
    #[pyo3(signature = (true_val="YES".to_string(), false_val="NO".to_string()))]
    fn new(true_val: String, false_val: String) -> PyClassInitializer<Self> {
        let mut base = BaseOutputParser::simple("boolean");
        base.true_val = true_val;
        base.false_val = false_val;
        PyClassInitializer::from(base).add_subclass(BooleanOutputParser {})
    }
}

#[pymethods]
impl PydanticOutputParser {
    #[new]
    fn new(pydantic_object: Py<PyAny>) -> PyClassInitializer<Self> {
        let mut base = BaseOutputParser::simple("pydantic");
        base.pydantic_object = Some(pydantic_object);
        PyClassInitializer::from(base).add_subclass(PydanticOutputParser {})
    }
}

#[pymethods]
impl BaseOutputParser {
    #[getter]
    fn pydantic_object<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        match &self.pydantic_object {
            Some(obj) => obj.clone_ref(py),
            None => py.None(),
        }
    }

    #[getter]
    fn true_val(&self) -> String {
        self.true_val.clone()
    }

    #[getter]
    fn false_val(&self) -> String {
        self.false_val.clone()
    }

    #[getter]
    fn _type(&self) -> &'static str {
        self.parser_type()
    }

    fn parse(&self, py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
        self.parse_text(py, text)
    }

    #[pyo3(signature = (result, *, partial=false))]
    fn parse_result(
        &self,
        py: Python<'_>,
        result: &Bound<'_, PyAny>,
        partial: bool,
    ) -> PyResult<Py<PyAny>> {
        let _ = partial;
        let mut text: Option<String> = None;
        for item in result.try_iter()? {
            let item = item?;
            if let Ok(s) = item.extract::<String>() {
                text = Some(s);
                break;
            }
            if let Ok(s) = item.getattr("text").and_then(|t| t.extract::<String>()) {
                text = Some(s);
                break;
            }
            if item.hasattr("message")? {
                let m = item.getattr("message")?;
                if let Ok(s) = m.getattr("text").and_then(|t| t.extract::<String>()) {
                    text = Some(s);
                    break;
                }
            }
        }
        let text = text.ok_or_else(|| {
            OutputParserException::new_err("Unable to extract text from parse_result input")
        })?;
        self.parse_text(py, &text)
    }

    fn get_format_instructions(&self, py: Python<'_>) -> PyResult<String> {
        self.format_instructions(py)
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
            "output_parsers".to_string(),
        ]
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
        let text = self.input_text(py, input)?;
        self.parse_text(py, &text)
    }

    #[pyo3(signature = (inputs, config=None, return_exceptions=false, **kwargs))]
    fn batch(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        return_exceptions: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (config, kwargs);
        let out = PyList::empty(py);
        for inp in inputs.try_iter()? {
            let inp = inp?;
            let res = self
                .input_text(py, &inp)
                .and_then(|t| self.parse_text(py, &t));
            match res {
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
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn stream(
        &self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (config, kwargs);
        if self.kind == "str" {
            let text = self.input_text(py, input)?;
            let items = vec![PyString::new(py, &text).into_any().unbind()];
            let s = Py::new(py, RustStream { items, idx: 0 })?;
            return Ok(s.into_any());
        }
        let text = self.input_text(py, input)?;
        let parsed = self.parse_text(py, &text)?;
        let s = Py::new(
            py,
            RustStream {
                items: vec![parsed],
                idx: 0,
            },
        )?;
        Ok(s.into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn transform(
        &self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (config, kwargs);
        let mut items = Vec::new();
        if input.is_instance_of::<PyString>() || input.is_instance_of::<BaseMessage>() {
            let s = self.stream(py, input, None, None)?;
            for v in s.bind(py).try_iter()? {
                items.push(v?.unbind());
            }
        } else {
            let mut acc = String::new();
            for chunk in input.try_iter()? {
                let chunk = chunk?;
                let text = self.input_text(py, &chunk)?;
                acc.push_str(&text);
                if self.kind == "str" {
                    items.push(PyString::new(py, &text).into_any().unbind());
                } else {
                    match self.parse_text(py, &acc) {
                        Ok(v) => items.push(v),
                        Err(_) => {}
                    }
                }
            }
            if self.kind != "str" && items.is_empty() && !acc.is_empty() {
                items.push(self.parse_text(py, &acc)?);
            }
        }
        let s = Py::new(py, RustStream { items, idx: 0 })?;
        Ok(s.into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn ainvoke<'py>(
        &self,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = self.invoke(py, input, config, kwargs)?;
        ready_future(py, v)
    }

    #[pyo3(signature = (inputs, config=None, return_exceptions=false, **kwargs))]
    fn abatch<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        return_exceptions: bool,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = self.batch(py, inputs, config, return_exceptions, kwargs)?;
        ready_future(py, v)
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

    fn __repr__(slf: &Bound<'_, Self>) -> String {
        format!("{}()", slf.get_type().name().map(|n| n.to_string()).unwrap_or_default())
    }
}

#[pyfunction]
pub fn parse_json_markdown(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    parse_json_value(py, text)
}

#[pyfunction]
#[pyo3(signature = (text, expected_keys))]
pub fn parse_and_check_json_markdown(
    py: Python<'_>,
    text: &str,
    expected_keys: Vec<String>,
) -> PyResult<Py<PyAny>> {
    let v = parse_json_value(py, text)?;
    let d = v
        .bind(py)
        .cast::<PyDict>()
        .map_err(|_| OutputParserException::new_err("Expected JSON object"))?;
    for k in &expected_keys {
        if !d.contains(k)? {
            return Err(OutputParserException::new_err(format!(
                "Expected keys {expected_keys:?} in JSON, got {:?}",
                d.keys()
            )));
        }
    }
    Ok(v)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BaseOutputParser>()?;
    m.add_class::<StrOutputParser>()?;
    m.add_class::<JsonOutputParser>()?;
    m.add_class::<SimpleJsonOutputParser>()?;
    m.add_class::<CommaSeparatedListOutputParser>()?;
    m.add_class::<NumberedListOutputParser>()?;
    m.add_class::<MarkdownListOutputParser>()?;
    m.add_class::<BooleanOutputParser>()?;
    m.add_class::<PydanticOutputParser>()?;
    m.add_class::<ListOutputParser>()?;
    m.add_function(wrap_pyfunction!(parse_json_markdown, m)?)?;
    m.add_function(wrap_pyfunction!(parse_and_check_json_markdown, m)?)?;
    Ok(())
}
