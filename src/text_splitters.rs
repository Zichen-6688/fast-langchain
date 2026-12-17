use std::collections::BTreeMap;

use regex::Regex;

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyAnyMethods, PyBool, PyDict, PyDictMethods, PyList, PyListMethods, PyString, PyStringMethods,
    PyTuple, PyTupleMethods,
};

use crate::documents::{document_metadata, document_page_content, new_document_with};

#[derive(Clone, Debug, PartialEq)]
enum KeepSep {
    No,
    Start,
    End,
}

impl KeepSep {
    fn from_py(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        match obj {
            None => Ok(KeepSep::No),
            Some(v) if v.is_none() => Ok(KeepSep::No),
            Some(v) => {
                if let Ok(b) = v.extract::<bool>() {
                    return Ok(if b { KeepSep::Start } else { KeepSep::No });
                }
                if let Ok(s) = v.extract::<String>() {
                    return match s.as_str() {
                        "start" => Ok(KeepSep::Start),
                        "end" => Ok(KeepSep::End),
                        "false" | "" => Ok(KeepSep::No),
                        "true" => Ok(KeepSep::Start),
                        other => Err(PyValueError::new_err(format!(
                            "Invalid keep_separator value: {other}"
                        ))),
                    };
                }
                Err(PyTypeError::new_err(
                    "keep_separator must be a bool, 'start', or 'end'",
                ))
            }
        }
    }

    fn is_no(&self) -> bool {
        matches!(self, KeepSep::No)
    }

    fn is_end(&self) -> bool {
        matches!(self, KeepSep::End)
    }
}

#[pyclass(subclass, module = "fast_langchain.text_splitters")]
pub struct TextSplitter {
    kind: String,
    chunk_size: usize,
    chunk_overlap: usize,
    length_function: Option<Py<PyAny>>,
    keep_separator: KeepSep,
    add_start_index: bool,
    strip_whitespace: bool,
    separator: String,
    is_separator_regex: bool,
    separators: Vec<String>,
    extra: Py<PyDict>,
}

#[pyclass(extends = TextSplitter, module = "fast_langchain.text_splitters")]
pub struct CharacterTextSplitter {}

#[pyclass(extends = TextSplitter, module = "fast_langchain.text_splitters")]
pub struct RecursiveCharacterTextSplitter {}

#[pyclass(extends = TextSplitter, module = "fast_langchain.text_splitters")]
pub struct MarkdownTextSplitter {}

#[pyclass(extends = TextSplitter, module = "fast_langchain.text_splitters")]
pub struct TokenTextSplitter {}

fn validate_sizes(chunk_size: i64, chunk_overlap: i64) -> PyResult<(usize, usize)> {
    if chunk_size <= 0 {
        return Err(PyValueError::new_err(format!(
            "chunk_size must be > 0, got {chunk_size}"
        )));
    }
    if chunk_overlap < 0 {
        return Err(PyValueError::new_err(format!(
            "chunk_overlap must be >= 0, got {chunk_overlap}"
        )));
    }
    if chunk_overlap > chunk_size {
        return Err(PyValueError::new_err(format!(
            "Got a larger chunk overlap ({chunk_overlap}) than chunk size ({chunk_size}), should be smaller."
        )));
    }
    Ok((chunk_size as usize, chunk_overlap as usize))
}

fn markdown_separators() -> Vec<String> {
    [
        "\n#{1,6} ",
        "```\n",
        "\n\\*\\*\\*+\n",
        "\n---+\n",
        "\n___+\n",
        "\n\n",
        "\n",
        " ",
        "",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

impl TextSplitter {
    fn base_new(
        py: Python<'_>,
        kind: &str,
        chunk_size: i64,
        chunk_overlap: i64,
        length_function: Option<&Bound<'_, PyAny>>,
        keep_separator: Option<&Bound<'_, PyAny>>,
        add_start_index: bool,
        strip_whitespace: bool,
        separator: String,
        is_separator_regex: bool,
        separators: Vec<String>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (chunk_size, chunk_overlap) = validate_sizes(chunk_size, chunk_overlap)?;
        let keep = KeepSep::from_py(keep_separator)?;
        let lf = match length_function {
            Some(f) if !f.is_none() => Some(f.clone().unbind()),
            _ => None,
        };
        let extra = match kwargs {
            Some(d) => d.copy()?.unbind(),
            None => PyDict::new(py).unbind(),
        };
        Ok(TextSplitter {
            kind: kind.to_string(),
            chunk_size,
            chunk_overlap,
            length_function: lf,
            keep_separator: keep,
            add_start_index,
            strip_whitespace,
            separator,
            is_separator_regex,
            separators,
            extra,
        })
    }

    fn length_of(&self, py: Python<'_>, s: &str) -> PyResult<usize> {
        match &self.length_function {
            Some(f) => {
                let r = f.bind(py).call1((s,))?;
                let n = r.extract::<i64>()?;
                Ok(n.max(0) as usize)
            }
            None => Ok(s.chars().count()),
        }
    }

    fn join_docs(&self, docs: &[String], separator: &str) -> Option<String> {
        let mut text = docs.join(separator);
        if self.strip_whitespace {
            text = text.trim().to_string();
        }
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }

    fn merge_splits(
        &self,
        py: Python<'_>,
        splits: Vec<String>,
        separator: &str,
    ) -> PyResult<Vec<String>> {
        let separator_len = self.length_of(py, separator)?;
        let mut docs: Vec<String> = Vec::new();
        let mut current: Vec<String> = Vec::new();
        let mut total: i64 = 0;
        let chunk_size = self.chunk_size as i64;
        let chunk_overlap = self.chunk_overlap as i64;
        let sep_len = separator_len as i64;

        for d in splits {
            let len_ = self.length_of(py, &d)? as i64;
            let sep_if_any = if !current.is_empty() { sep_len } else { 0 };
            if total + len_ + sep_if_any > chunk_size {
                if !current.is_empty() {
                    if let Some(doc) = self.join_docs(&current, separator) {
                        docs.push(doc);
                    }
                    loop {
                        let sep2 = if !current.is_empty() { sep_len } else { 0 };
                        let cond = total > chunk_overlap
                            || (total + len_ + sep2 > chunk_size && total > 0);
                        if !cond || current.is_empty() {
                            break;
                        }
                        let first_len = self.length_of(py, &current[0])? as i64;
                        let extra = if current.len() > 1 { sep_len } else { 0 };
                        total -= first_len + extra;
                        if total < 0 {
                            total = 0;
                        }
                        current.remove(0);
                    }
                }
            }
            current.push(d);
            total += len_ + if current.len() > 1 { sep_len } else { 0 };
        }
        if let Some(doc) = self.join_docs(&current, separator) {
            docs.push(doc);
        }
        Ok(docs)
    }

    fn split_text_with_regex(
        py: Python<'_>,
        text: &str,
        separator_pattern: &str,
        keep: &KeepSep,
    ) -> PyResult<Vec<String>> {
        if separator_pattern.is_empty() {
            return Ok(text.chars().map(|c| c.to_string()).collect());
        }
        let has_lookaround = separator_pattern.contains("(?=")
            || separator_pattern.contains("(?!")
            || separator_pattern.contains("(?<=")
            || separator_pattern.contains("(?<!");
        if has_lookaround {
            let re = py.import("re")?;
            if keep.is_no() {
                let parts = re.call_method1("split", (separator_pattern, text))?;
                let mut out = Vec::new();
                for p in parts.try_iter()? {
                    let s: String = p?.extract()?;
                    if !s.is_empty() {
                        out.push(s);
                    }
                }
                return Ok(out);
            }
            let pat = format!("({separator_pattern})");
            let parts = re.call_method1("split", (pat, text))?;
            let mut pieces: Vec<String> = Vec::new();
            for p in parts.try_iter()? {
                pieces.push(p?.extract()?);
            }
            return Ok(combine_keep(pieces, keep));
        }
        let re = Regex::new(separator_pattern)
            .map_err(|e| PyValueError::new_err(format!("Invalid separator regex: {e}")))?;
        let matches: Vec<(usize, usize)> = re
            .find_iter(text)
            .map(|m| (m.start(), m.end()))
            .collect();
        if matches.is_empty() {
            return Ok(if text.is_empty() {
                vec![]
            } else {
                vec![text.to_string()]
            });
        }
        if keep.is_no() {
            let mut out = Vec::new();
            let mut last = 0usize;
            for (s, e) in &matches {
                let part = &text[last..*s];
                if !part.is_empty() {
                    out.push(part.to_string());
                }
                last = *e;
            }
            let tail = &text[last..];
            if !tail.is_empty() {
                out.push(tail.to_string());
            }
            return Ok(out);
        }
        let mut pieces = Vec::new();
        let mut last = 0usize;
        for (s, e) in &matches {
            pieces.push(text[last..*s].to_string());
            pieces.push(text[*s..*e].to_string());
            last = *e;
        }
        pieces.push(text[last..].to_string());
        Ok(combine_keep(pieces, keep))
    }

    fn split_character(&self, py: Python<'_>, text: &str) -> PyResult<Vec<String>> {
        let sep_pattern = if self.is_separator_regex {
            self.separator.clone()
        } else {
            regex::escape(&self.separator)
        };
        let splits = Self::split_text_with_regex(py, text, &sep_pattern, &self.keep_separator)?;
        let is_lookaround = self.is_separator_regex
            && ["(?=", "(?<!", "(?<=", "(?!"]
                .iter()
                .any(|p| self.separator.starts_with(p));
        let merge_sep = if !self.keep_separator.is_no() || is_lookaround {
            String::new()
        } else {
            self.separator.clone()
        };
        self.merge_splits(py, splits, &merge_sep)
    }

    fn split_recursive(
        &self,
        py: Python<'_>,
        text: &str,
        separators: &[String],
    ) -> PyResult<Vec<String>> {
        let mut final_chunks: Vec<String> = Vec::new();
        let mut separator: String = separators
            .last()
            .cloned()
            .unwrap_or_else(|| "".to_string());
        let mut new_separators: Vec<String> = Vec::new();
        for (i, s_) in separators.iter().enumerate() {
            if s_.is_empty() {
                separator = String::new();
                new_separators = separators[i + 1..].to_vec();
                break;
            }
            let found = if self.is_separator_regex {
                Regex::new(s_)
                    .map(|re| re.is_match(text))
                    .unwrap_or(false)
            } else {
                text.contains(s_)
            };
            if found {
                separator = s_.clone();
                new_separators = separators[i + 1..].to_vec();
                break;
            }
        }
        let sep_pattern = if self.is_separator_regex {
            separator.clone()
        } else {
            regex::escape(&separator)
        };
        let splits = Self::split_text_with_regex(py, text, &sep_pattern, &self.keep_separator)?;
        let merge_sep = if self.keep_separator.is_no() {
            separator.clone()
        } else {
            String::new()
        };
        let mut good_splits: Vec<String> = Vec::new();
        for s in splits {
            let len = self.length_of(py, &s)?;
            if len < self.chunk_size {
                good_splits.push(s);
            } else {
                if !good_splits.is_empty() {
                    let merged = self.merge_splits(py, std::mem::take(&mut good_splits), &merge_sep)?;
                    final_chunks.extend(merged);
                }
                if new_separators.is_empty() {
                    final_chunks.push(s);
                } else {
                    let other = self.split_recursive(py, &s, &new_separators)?;
                    final_chunks.extend(other);
                }
            }
        }
        if !good_splits.is_empty() {
            let merged = self.merge_splits(py, good_splits, &merge_sep)?;
            final_chunks.extend(merged);
        }
        Ok(final_chunks)
    }

    fn split_text_impl(&self, py: Python<'_>, text: &str) -> PyResult<Vec<String>> {
        match self.kind.as_str() {
            "character" => self.split_character(py, text),
            "recursive" | "markdown" => self.split_recursive(py, text, &self.separators),
            "token" => {
                // Approximate token splitting by whitespace.
                let words: Vec<String> = text
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .collect();
                self.merge_splits(py, words, " ")
            }
            _ => Err(PyNotImplementedError::new_err(
                "split_text must be implemented by subclass",
            )),
        }
    }

    fn create_documents_impl(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        metadatas: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let mut text_vec: Vec<String> = Vec::new();
        for t in texts.try_iter()? {
            text_vec.push(t?.extract::<String>()?);
        }
        let md_list: Vec<Bound<'_, PyAny>> = match metadatas {
            Some(m) if !m.is_none() => {
                let mut out = Vec::new();
                for d in m.try_iter()? {
                    out.push(d?);
                }
                out
            }
            _ => Vec::new(),
        };
        let out = PyList::empty(py);
        let copy_mod = py.import("copy")?;
        for (i, text) in text_vec.iter().enumerate() {
            let mut index: i64 = 0;
            let mut previous_chunk_len: i64 = 0;
            let chunks = self.split_text_impl(py, text)?;
            let base_meta = if let Some(m) = md_list.get(i) {
                m.cast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("metadata must be a dict"))?
                    .clone()
            } else {
                PyDict::new(py)
            };
            for chunk in chunks {
                let meta_obj = copy_mod.call_method1("deepcopy", (&base_meta,))?;
                let metadata = meta_obj.cast::<PyDict>()?.clone();
                if self.add_start_index {
                    let offset = index + previous_chunk_len - self.chunk_overlap as i64;
                    index = find_char_index(text, &chunk, offset.max(0));
                    metadata.set_item("start_index", index)?;
                    previous_chunk_len = chunk.chars().count() as i64;
                }
                let doc = new_document_with(py, &chunk, &metadata, None)?;
                out.append(doc)?;
            }
        }
        Ok(out.unbind().into_any())
    }

    fn split_documents_impl(
        &self,
        py: Python<'_>,
        documents: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let mut texts: Vec<String> = Vec::new();
        let mut metas: Vec<Py<PyDict>> = Vec::new();
        for doc in documents.try_iter()? {
            let doc = doc?;
            texts.push(document_page_content(py, &doc)?);
            let md = document_metadata(py, &doc)?;
            metas.push(md.unbind());
        }
        let out = PyList::empty(py);
        let copy_mod = py.import("copy")?;
        for (i, text) in texts.iter().enumerate() {
            let mut index: i64 = 0;
            let mut previous_chunk_len: i64 = 0;
            let chunks = self.split_text_impl(py, text)?;
            let base_meta = metas[i].bind(py);
            for chunk in chunks {
                let meta_obj = copy_mod.call_method1("deepcopy", (base_meta,))?;
                let metadata = meta_obj.cast::<PyDict>()?;
                if self.add_start_index {
                    let offset = index + previous_chunk_len - self.chunk_overlap as i64;
                    index = find_char_index(text, &chunk, offset.max(0));
                    metadata.set_item("start_index", index)?;
                    previous_chunk_len = chunk.chars().count() as i64;
                }
                let doc = new_document_with(py, &chunk, metadata, None)?;
                out.append(doc)?;
            }
        }
        Ok(out.unbind().into_any())
    }
}

fn combine_keep(pieces: Vec<String>, keep: &KeepSep) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if pieces.is_empty() {
        return out;
    }
    if keep.is_end() {
        let mut i = 0;
        while i < pieces.len() {
            let mut s = pieces[i].clone();
            if i + 1 < pieces.len() {
                s.push_str(&pieces[i + 1]);
            }
            if !s.is_empty() {
                out.push(s);
            }
            i += 2;
        }
    } else {
        if !pieces[0].is_empty() {
            out.push(pieces[0].clone());
        }
        let mut i = 1;
        while i < pieces.len() {
            let mut s = pieces[i].clone();
            if i + 1 < pieces.len() {
                s.push_str(&pieces[i + 1]);
            }
            if !s.is_empty() {
                out.push(s);
            }
            i += 2;
        }
    }
    out
}

fn find_char_index(text: &str, needle: &str, start: i64) -> i64 {
    let chars: Vec<char> = text.chars().collect();
    let nchars: Vec<char> = needle.chars().collect();
    let start = start.max(0) as usize;
    if nchars.is_empty() {
        return start.min(chars.len()) as i64;
    }
    if start > chars.len() || nchars.len() > chars.len() {
        return -1;
    }
    for i in start..=(chars.len() - nchars.len()) {
        if chars[i..i + nchars.len()] == nchars[..] {
            return i as i64;
        }
    }
    -1
}

fn language_str(language: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = language.extract::<String>() {
        return Ok(s.to_lowercase());
    }
    if language.hasattr("value")? {
        if let Ok(s) = language.getattr("value")?.extract::<String>() {
            return Ok(s.to_lowercase());
        }
    }
    Ok(language.str()?.to_string_lossy().to_lowercase())
}

fn separators_for_language(language: &str) -> PyResult<Vec<String>> {
    let seps: Vec<&str> = match language {
        "python" | "py" => vec!["\nclass ", "\ndef ", "\n\tdef ", "\n\n", "\n", " ", ""],
        "js" | "javascript" => vec![
            "\nfunction ", "\nconst ", "\nlet ", "\nvar ", "\nclass ", "\nif ", "\nfor ",
            "\nwhile ", "\nswitch ", "\ncase ", "\ndefault ", "\n\n", "\n", " ", "",
        ],
        "ts" | "typescript" => vec![
            "\nenum ", "\ninterface ", "\nnamespace ", "\ntype ", "\nclass ", "\nfunction ",
            "\nconst ", "\nlet ", "\nvar ", "\nif ", "\nfor ", "\nwhile ", "\nswitch ",
            "\ncase ", "\ndefault ", "\n\n", "\n", " ", "",
        ],
        "markdown" => vec![
            "\n#{1,6} ",
            "```\n",
            "\n\\*\\*\\*+\n",
            "\n---+\n",
            "\n___+\n",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        "rust" | "rs" => vec![
            "\nfn ", "\nconst ", "\nlet ", "\nif ", "\nwhile ", "\nfor ", "\nloop ",
            "\nmatch ", "\n\n", "\n", " ", "",
        ],
        "go" | "golang" => vec![
            "\nfunc ", "\nvar ", "\nconst ", "\ntype ", "\nif ", "\nfor ", "\nswitch ",
            "\ncase ", "\n\n", "\n", " ", "",
        ],
        "java" => vec![
            "\nclass ", "\npublic ", "\nprotected ", "\nprivate ", "\nstatic ", "\nif ",
            "\nfor ", "\nwhile ", "\nswitch ", "\ncase ", "\n\n", "\n", " ", "",
        ],
        "cpp" | "c" => vec![
            "\nclass ", "\nvoid ", "\nint ", "\nfloat ", "\ndouble ", "\nif ", "\nfor ",
            "\nwhile ", "\nswitch ", "\ncase ", "\n\n", "\n", " ", "",
        ],
        "html" => vec![
            "<body", "<div", "<p", "<br", "<li", "<h1", "<h2", "<h3", "<h4", "<h5", "<h6",
            "<span", "<table", "<tr", "<td", "<th", "<ul", "<ol", "<header", "<footer",
            "<nav", "<head", "<style", "<script", "<meta", "<title", "",
        ],
        "ruby" | "rb" => vec![
            "\ndef ", "\nclass ", "\nif ", "\nunless ", "\nwhile ", "\nfor ", "\ndo ",
            "\nbegin ", "\nrescue ", "\n\n", "\n", " ", "",
        ],
        "php" => vec![
            "\nfunction ", "\nclass ", "\nif ", "\nforeach ", "\nwhile ", "\ndo ",
            "\nswitch ", "\ncase ", "\n\n", "\n", " ", "",
        ],
        "scala" => vec![
            "\nclass ", "\nobject ", "\ndef ", "\nval ", "\nvar ", "\nif ", "\nfor ",
            "\nwhile ", "\nmatch ", "\ncase ", "\n\n", "\n", " ", "",
        ],
        "swift" => vec![
            "\nfunc ", "\nclass ", "\nstruct ", "\nenum ", "\nif ", "\nfor ", "\nwhile ",
            "\ndo ", "\nswitch ", "\ncase ", "\n\n", "\n", " ", "",
        ],
        "kotlin" => vec![
            "\nclass ", "\npublic ", "\nprotected ", "\nprivate ", "\ninternal ",
            "\ncompanion ", "\nfun ", "\nval ", "\nvar ", "\nif ", "\nfor ", "\nwhile ",
            "\nwhen ", "\nelse ", "\n\n", "\n", " ", "",
        ],
        other => {
            return Err(PyValueError::new_err(format!(
                "Language {other} is not implemented yet!"
            )))
        }
    };
    Ok(seps.into_iter().map(|s| s.to_string()).collect())
}

#[pymethods]
impl TextSplitter {
    #[new]
    #[pyo3(signature = (chunk_size=4000, chunk_overlap=200, length_function=None, keep_separator=None, add_start_index=false, strip_whitespace=true, **kwargs))]
    fn new(
        py: Python<'_>,
        chunk_size: i64,
        chunk_overlap: i64,
        length_function: Option<&Bound<'_, PyAny>>,
        keep_separator: Option<&Bound<'_, PyAny>>,
        add_start_index: bool,
        strip_whitespace: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Self::base_new(
            py,
            "base",
            chunk_size,
            chunk_overlap,
            length_function,
            keep_separator,
            add_start_index,
            strip_whitespace,
            "\n\n".to_string(),
            false,
            vec![],
            kwargs,
        )
    }

    #[getter]
    fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    #[setter]
    fn set_chunk_size(&mut self, value: i64) -> PyResult<()> {
        if value <= 0 {
            return Err(PyValueError::new_err("chunk_size must be > 0"));
        }
        self.chunk_size = value as usize;
        Ok(())
    }

    #[getter]
    fn chunk_overlap(&self) -> usize {
        self.chunk_overlap
    }

    #[setter]
    fn set_chunk_overlap(&mut self, value: i64) -> PyResult<()> {
        if value < 0 {
            return Err(PyValueError::new_err("chunk_overlap must be >= 0"));
        }
        self.chunk_overlap = value as usize;
        Ok(())
    }

    #[getter]
    fn keep_separator<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        match &self.keep_separator {
            KeepSep::No => PyBool::new(py, false).to_owned().into_any().unbind(),
            KeepSep::Start => PyString::new(py, "start").into_any().unbind(),
            KeepSep::End => PyString::new(py, "end").into_any().unbind(),
        }
    }

    #[getter]
    fn add_start_index(&self) -> bool {
        self.add_start_index
    }

    #[getter]
    fn strip_whitespace(&self) -> bool {
        self.strip_whitespace
    }

    #[getter]
    fn length_function<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        match &self.length_function {
            Some(f) => Ok(f.clone_ref(py)),
            None => Ok(py.import("builtins")?.getattr("len")?.unbind()),
        }
    }

    #[getter]
    fn separator(&self) -> String {
        self.separator.clone()
    }

    #[getter]
    fn is_separator_regex(&self) -> bool {
        self.is_separator_regex
    }

    #[getter]
    fn separators(&self) -> Vec<String> {
        self.separators.clone()
    }

    fn split_text(&self, py: Python<'_>, text: &str) -> PyResult<Vec<String>> {
        self.split_text_impl(py, text)
    }

    fn _split_text_with_regex(
        &self,
        py: Python<'_>,
        text: &str,
        separator: &str,
        keep_separator: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let keep = if keep_separator.is_some() {
            KeepSep::from_py(keep_separator)?
        } else {
            self.keep_separator.clone()
        };
        Self::split_text_with_regex(py, text, separator, &keep)
    }

    fn _merge_splits(
        &self,
        py: Python<'_>,
        splits: Vec<String>,
        separator: &str,
    ) -> PyResult<Vec<String>> {
        self.merge_splits(py, splits, separator)
    }

    fn _join_docs(&self, docs: Vec<String>, separator: &str) -> Option<String> {
        self.join_docs(&docs, separator)
    }

    #[pyo3(signature = (texts, metadatas=None))]
    fn create_documents(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        metadatas: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.create_documents_impl(py, texts, metadatas)
    }

    fn split_documents(
        &self,
        py: Python<'_>,
        documents: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.split_documents_impl(py, documents)
    }

    fn transform_documents(
        &self,
        py: Python<'_>,
        documents: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.split_documents_impl(py, documents)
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
        if input.is_instance_of::<PyString>() {
            let list = PyList::new(py, [input])?;
            return self.create_documents_impl(py, list.as_any(), None);
        }
        self.split_documents_impl(py, input)
    }

    #[pyo3(signature = (input))]
    fn __call__(&self, py: Python<'_>, input: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.invoke(py, input, None, None)
    }

    #[classmethod]
    #[pyo3(signature = (language, **kwargs))]
    fn from_language(
        cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        language: &Bound<'_, PyAny>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let lang = language_str(language)?;
        let seps = separators_for_language(&lang)?;
        let mut d = match kwargs {
            Some(k) => k.copy()?,
            None => PyDict::new(py),
        };
        let sep_list = PyList::new(py, seps)?;
        d.set_item("separators", sep_list)?;
        d.set_item("is_separator_regex", true)?;
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[classmethod]
    fn get_separators_for_language(
        cls: &Bound<'_, pyo3::types::PyType>,
        _py: Python<'_>,
        language: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<String>> {
        let _ = cls;
        let lang = language_str(language)?;
        separators_for_language(&lang)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> String {
        let b = slf.borrow();
        format!(
            "{}(chunk_size={}, chunk_overlap={})",
            slf.get_type().name().map(|n| n.to_string()).unwrap_or_default(),
            b.chunk_size,
            b.chunk_overlap
        )
    }
}

#[pymethods]
impl CharacterTextSplitter {
    #[new]
    #[pyo3(signature = (separator="\n\n".to_string(), is_separator_regex=false, chunk_size=4000, chunk_overlap=200, length_function=None, keep_separator=None, add_start_index=false, strip_whitespace=true, **kwargs))]
    fn new(
        py: Python<'_>,
        separator: String,
        is_separator_regex: bool,
        chunk_size: i64,
        chunk_overlap: i64,
        length_function: Option<&Bound<'_, PyAny>>,
        keep_separator: Option<&Bound<'_, PyAny>>,
        add_start_index: bool,
        strip_whitespace: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = TextSplitter::base_new(
            py,
            "character",
            chunk_size,
            chunk_overlap,
            length_function,
            keep_separator,
            add_start_index,
            strip_whitespace,
            separator,
            is_separator_regex,
            vec![],
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(CharacterTextSplitter {}))
    }
}

#[pymethods]
impl RecursiveCharacterTextSplitter {
    #[new]
    #[pyo3(signature = (separators=None, keep_separator=None, is_separator_regex=false, chunk_size=4000, chunk_overlap=200, length_function=None, add_start_index=false, strip_whitespace=true, **kwargs))]
    fn new(
        py: Python<'_>,
        separators: Option<&Bound<'_, PyAny>>,
        keep_separator: Option<&Bound<'_, PyAny>>,
        is_separator_regex: bool,
        chunk_size: i64,
        chunk_overlap: i64,
        length_function: Option<&Bound<'_, PyAny>>,
        add_start_index: bool,
        strip_whitespace: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let default_keep = true.into_pyobject(py)?;
        let keep_arg: Option<&Bound<'_, PyAny>> = match keep_separator {
            None => Some(default_keep.as_any()),
            Some(v) => Some(v),
        };
        let seps: Vec<String> = match separators {
            Some(s) if !s.is_none() => {
                let mut out = Vec::new();
                for item in s.try_iter()? {
                    out.push(item?.extract::<String>()?);
                }
                if out.is_empty() {
                    vec!["\n\n", "\n", " ", ""].into_iter().map(|x| x.to_string()).collect()
                } else {
                    out
                }
            }
            _ => vec!["\n\n", "\n", " ", ""]
                .into_iter()
                .map(|x| x.to_string())
                .collect(),
        };
        let base = TextSplitter::base_new(
            py,
            "recursive",
            chunk_size,
            chunk_overlap,
            length_function,
            keep_arg,
            add_start_index,
            strip_whitespace,
            "\n\n".to_string(),
            is_separator_regex,
            seps,
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(RecursiveCharacterTextSplitter {}))
    }

    #[classmethod]
    #[pyo3(signature = (language, **kwargs))]
    fn from_language(
        cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        language: &Bound<'_, PyAny>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let lang = language_str(language)?;
        let seps = separators_for_language(&lang)?;
        let mut d = match kwargs {
            Some(k) => k.copy()?,
            None => PyDict::new(py),
        };
        let sep_list = PyList::new(py, seps)?;
        d.set_item("separators", sep_list)?;
        d.set_item("is_separator_regex", true)?;
        Ok(cls.call((), Some(&d))?.unbind())
    }

    #[classmethod]
    fn get_separators_for_language(
        cls: &Bound<'_, pyo3::types::PyType>,
        _py: Python<'_>,
        language: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<String>> {
        let _ = cls;
        let lang = language_str(language)?;
        separators_for_language(&lang)
    }
}

#[pymethods]
impl MarkdownTextSplitter {
    #[new]
    #[pyo3(signature = (chunk_size=4000, chunk_overlap=200, length_function=None, keep_separator=None, add_start_index=false, strip_whitespace=true, **kwargs))]
    fn new(
        py: Python<'_>,
        chunk_size: i64,
        chunk_overlap: i64,
        length_function: Option<&Bound<'_, PyAny>>,
        keep_separator: Option<&Bound<'_, PyAny>>,
        add_start_index: bool,
        strip_whitespace: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let default_keep = true.into_pyobject(py)?;
        let keep_arg: Option<&Bound<'_, PyAny>> = match keep_separator {
            None => Some(default_keep.as_any()),
            Some(v) => Some(v),
        };
        let base = TextSplitter::base_new(
            py,
            "markdown",
            chunk_size,
            chunk_overlap,
            length_function,
            keep_arg,
            add_start_index,
            strip_whitespace,
            "\n\n".to_string(),
            true,
            markdown_separators(),
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(MarkdownTextSplitter {}))
    }
}

#[pymethods]
impl TokenTextSplitter {
    #[new]
    #[pyo3(signature = (chunk_size=400, chunk_overlap=0, **kwargs))]
    fn new(
        py: Python<'_>,
        chunk_size: i64,
        chunk_overlap: i64,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = TextSplitter::base_new(
            py,
            "token",
            chunk_size,
            chunk_overlap,
            None,
            None,
            false,
            true,
            " ".to_string(),
            false,
            vec!["\n\n".to_string(), "\n".to_string(), " ".to_string(), "".to_string()],
            kwargs,
        )?;
        Ok(PyClassInitializer::from(base).add_subclass(TokenTextSplitter {}))
    }
}

// ---------------------------------------------------------------------------
// MarkdownHeaderTextSplitter
// ---------------------------------------------------------------------------

#[pyclass(module = "fast_langchain.text_splitters")]
pub struct MarkdownHeaderTextSplitter {
    headers: Vec<(String, String)>,
    return_each_line: bool,
    strip_headers: bool,
    custom_header_patterns: BTreeMap<String, i64>,
}

#[pymethods]
impl MarkdownHeaderTextSplitter {
    #[new]
    #[pyo3(signature = (headers_to_split_on, return_each_line=false, strip_headers=true, custom_header_patterns=None))]
    fn new(
        headers_to_split_on: &Bound<'_, PyAny>,
        return_each_line: bool,
        strip_headers: bool,
        custom_header_patterns: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut headers: Vec<(String, String)> = Vec::new();
        for item in headers_to_split_on.try_iter()? {
            let item = item?;
            if let Ok(t) = item.cast::<PyTuple>() {
                let sep: String = t.get_item(0)?.extract()?;
                let name_obj = t.get_item(1)?;
                let name = if name_obj.is_none() {
                    String::new()
                } else {
                    name_obj.extract::<String>()?
                };
                headers.push((sep, name));
            } else if let Ok(l) = item.cast::<PyList>() {
                let sep: String = l.get_item(0)?.extract()?;
                let name_obj = l.get_item(1)?;
                let name = if name_obj.is_none() {
                    String::new()
                } else {
                    name_obj.extract::<String>()?
                };
                headers.push((sep, name));
            } else {
                return Err(PyTypeError::new_err(
                    "headers_to_split_on must be a list of (separator, name) tuples",
                ));
            }
        }
        headers.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        let mut custom = BTreeMap::new();
        if let Some(obj) = custom_header_patterns {
            if !obj.is_none() {
                let d = obj
                    .cast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("custom_header_patterns must be a dict"))?;
                for (k, v) in d.iter() {
                    custom.insert(k.extract::<String>()?, v.extract::<i64>()?);
                }
            }
        }
        Ok(MarkdownHeaderTextSplitter {
            headers,
            return_each_line,
            strip_headers,
            custom_header_patterns: custom,
        })
    }

    #[getter]
    fn return_each_line(&self) -> bool {
        self.return_each_line
    }

    #[getter]
    fn strip_headers(&self) -> bool {
        self.strip_headers
    }

    #[getter]
    fn headers_to_split_on(&self) -> Vec<(String, String)> {
        self.headers.clone()
    }

    #[pyo3(signature = (text))]
    fn split_text(&self, py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
        self.split_text_impl(py, text)
    }

    fn split_documents(
        &self,
        py: Python<'_>,
        documents: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let out = PyList::empty(py);
        for doc in documents.try_iter()? {
            let doc = doc?;
            let text = document_page_content(py, &doc)?;
            let docs = self.split_text_impl(py, &text)?;
            for d in docs.bind(py).try_iter()? {
                out.append(d?)?;
            }
        }
        Ok(out.unbind().into_any())
    }
}

impl MarkdownHeaderTextSplitter {
    fn is_custom_header(&self, line: &str, sep: &str) -> bool {
        if !self.custom_header_patterns.contains_key(sep) {
            return false;
        }
        if line.len() <= sep.len() * 2 {
            return false;
        }
        if !line.starts_with(sep) || !line.ends_with(sep) {
            return false;
        }
        let inner = &line[sep.len()..line.len() - sep.len()];
        let trimmed = inner.trim();
        if trimmed.is_empty() {
            return false;
        }
        let all_sep = trimmed
            .chars()
            .all(|c| sep.contains(c) || c == ' ');
        !all_sep
    }

    fn split_text_impl(&self, py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
        type Meta = BTreeMap<String, String>;
        let mut lines_with_meta: Vec<(String, Meta)> = Vec::new();
        let mut current_content: Vec<String> = Vec::new();
        let mut current_meta: Meta = BTreeMap::new();
        let mut header_stack: Vec<(i64, String)> = Vec::new();
        let mut initial_meta: Meta = BTreeMap::new();
        let mut in_code_block = false;
        let mut opening_fence = String::new();

        let flush =
            |lines_with_meta: &mut Vec<(String, Meta)>,
             current_content: &mut Vec<String>,
             current_meta: &Meta| {
                if !current_content.is_empty() {
                    lines_with_meta.push((current_content.join("\n"), current_meta.clone()));
                    current_content.clear();
                }
            };

        for raw_line in text.split('\n') {
            let stripped_line: String = raw_line
                .trim()
                .chars()
                .filter(|c| *c == ' ' || !c.is_control())
                .collect();
            if !in_code_block {
                if stripped_line.starts_with("```") && stripped_line.matches("```").count() == 1 {
                    in_code_block = true;
                    opening_fence = "```".to_string();
                } else if stripped_line.starts_with("~~~") {
                    in_code_block = true;
                    opening_fence = "~~~".to_string();
                }
            } else if stripped_line.starts_with(&opening_fence) {
                in_code_block = false;
                opening_fence.clear();
            }
            if in_code_block {
                current_content.push(stripped_line);
                continue;
            }
            let mut matched_header = false;
            for (sep, name) in &self.headers {
                let sep_len = sep.chars().count();
                let line_chars: Vec<char> = stripped_line.chars().collect();
                let is_standard = stripped_line.starts_with(sep)
                    && (line_chars.len() == sep_len
                        || line_chars.get(sep_len).copied() == Some(' '));
                let is_custom = if is_standard {
                    false
                } else {
                    self.is_custom_header(&stripped_line, sep)
                };
                if is_standard || is_custom {
                    if !name.is_empty() {
                        let level = if let Some(l) = self.custom_header_patterns.get(sep) {
                            *l
                        } else {
                            sep.matches('#').count() as i64
                        };
                        while let Some((stack_level, _)) = header_stack.last() {
                            if *stack_level >= level {
                                let popped = header_stack.pop().unwrap();
                                initial_meta.remove(&popped.1);
                            } else {
                                break;
                            }
                        }
                        let header_text = if is_custom {
                            let body: String = line_chars[sep_len..line_chars.len() - sep_len]
                                .iter()
                                .collect();
                            body.trim().to_string()
                        } else {
                            line_chars[sep_len..].iter().collect::<String>().trim().to_string()
                        };
                        header_stack.push((level, name.clone()));
                        initial_meta.insert(name.clone(), header_text);
                    }
                    flush(&mut lines_with_meta, &mut current_content, &current_meta);
                    if !self.strip_headers {
                        current_content.push(stripped_line.clone());
                    }
                    matched_header = true;
                    break;
                }
            }
            if !matched_header {
                if !stripped_line.is_empty() {
                    current_content.push(stripped_line);
                } else if !current_content.is_empty() {
                    flush(&mut lines_with_meta, &mut current_content, &current_meta);
                }
            }
            current_meta = initial_meta.clone();
        }
        if !current_content.is_empty() {
            lines_with_meta.push((current_content.join("\n"), current_meta.clone()));
        }

        let final_chunks: Vec<(String, Meta)> = if self.return_each_line {
            lines_with_meta
        } else {
            let mut aggregated: Vec<(String, Meta)> = Vec::new();
            for (content, meta) in lines_with_meta {
                if let Some(last) = aggregated.last_mut() {
                    if last.1 == meta {
                        last.0.push_str("  \n");
                        last.0.push_str(&content);
                        continue;
                    }
                    let last_line_is_header = last
                        .0
                        .split('\n')
                        .last()
                        .map(|l| l.starts_with('#'))
                        .unwrap_or(false);
                    if last.1.len() < meta.len() && last_line_is_header && !self.strip_headers {
                        last.0.push_str("  \n");
                        last.0.push_str(&content);
                        last.1 = meta;
                        continue;
                    }
                }
                aggregated.push((content, meta));
            }
            aggregated
        };

        let out = PyList::empty(py);
        for (content, meta) in final_chunks {
            let d = PyDict::new(py);
            for (k, v) in meta {
                d.set_item(k, v)?;
            }
            let doc = new_document_with(py, &content, &d, None)?;
            out.append(doc)?;
        }
        Ok(out.unbind().into_any())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TextSplitter>()?;
    m.add_class::<CharacterTextSplitter>()?;
    m.add_class::<RecursiveCharacterTextSplitter>()?;
    m.add_class::<MarkdownTextSplitter>()?;
    m.add_class::<TokenTextSplitter>()?;
    m.add_class::<MarkdownHeaderTextSplitter>()?;
    Ok(())
}
