use uuid::Uuid;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyAnyMethods, PyDict, PyDictMethods, PyList, PyListMethods, PyString, PyStringMethods,
    PyTuple, PyTupleMethods, PyType,
};

use crate::documents::{
    document_id, document_metadata, document_page_content, new_document_with,
};
use crate::runnables::{pipe, ready_future, ror_pipe};

struct Entry {
    id: String,
    vector: Vec<f64>,
    text: String,
    metadata: Py<PyDict>,
}

#[pyclass(subclass, module = "fast_langchain.vectorstores")]
pub struct VectorStore {
    embedding: Option<Py<PyAny>>,
    entries: Vec<Entry>,
}

#[pyclass(extends = VectorStore, module = "fast_langchain.vectorstores")]
pub struct InMemoryVectorStore {}

fn extract_vector(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let mut out = Vec::new();
    for v in obj.try_iter()? {
        let v = v?;
        if let Ok(f) = v.extract::<f64>() {
            out.push(f);
        } else if let Ok(i) = v.extract::<i64>() {
            out.push(i as f64);
        } else {
            return Err(PyTypeError::new_err("vector elements must be numbers"));
        }
    }
    Ok(out)
}

fn extract_vectors(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    for v in obj.try_iter()? {
        out.push(extract_vector(&v?)?);
    }
    Ok(out)
}

fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

impl VectorStore {
    fn embedding_obj<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(self.embedding.as_ref().map(|e| e.bind(py).clone()))
    }

    fn embed_documents_vec(
        &self,
        py: Python<'_>,
        texts: &[String],
    ) -> PyResult<Vec<Vec<f64>>> {
        let emb = self
            .embedding_obj(py)?
            .ok_or_else(|| PyValueError::new_err("embedding is required"))?;
        if emb.hasattr("embed_documents")? {
            let list = PyList::new(py, texts)?;
            let res = emb.call_method1("embed_documents", (list,))?;
            let vectors = extract_vectors(&res)?;
            return Ok(vectors);
        }
        if emb.hasattr("embed_query")? {
            let mut out = Vec::new();
            for t in texts {
                let v = emb.call_method1("embed_query", (t.as_str(),))?;
                out.push(extract_vector(&v)?);
            }
            return Ok(out);
        }
        Err(PyTypeError::new_err(
            "embedding must provide embed_documents or embed_query",
        ))
    }

    fn embed_query_vec(&self, py: Python<'_>, query: &str) -> PyResult<Vec<f64>> {
        let emb = self
            .embedding_obj(py)?
            .ok_or_else(|| PyValueError::new_err("embedding is required"))?;
        if emb.hasattr("embed_query")? {
            let res = emb.call_method1("embed_query", (query,))?;
            return extract_vector(&res);
        }
        if emb.hasattr("embed_documents")? {
            let list = PyList::new(py, [query])?;
            let res = emb.call_method1("embed_documents", (list,))?;
            let mut vectors = extract_vectors(&res)?;
            if let Some(v) = vectors.pop() {
                return Ok(v);
            }
            return Err(PyValueError::new_err("embedding returned no vectors"));
        }
        Err(PyTypeError::new_err(
            "embedding must provide embed_query or embed_documents",
        ))
    }

    fn add_texts_impl(
        &mut self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        metadatas: Option<&Bound<'_, PyAny>>,
        ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let mut text_vec: Vec<String> = Vec::new();
        for t in texts.try_iter()? {
            text_vec.push(t?.extract::<String>()?);
        }
        let md_list: Option<Vec<Bound<'_, PyAny>>> = match metadatas {
            Some(m) if !m.is_none() => {
                let mut v = Vec::new();
                for d in m.try_iter()? {
                    v.push(d?);
                }
                Some(v)
            }
            _ => None,
        };
        let ids_vec: Option<Vec<String>> = match ids {
            Some(v) if !v.is_none() => {
                let mut out = Vec::new();
                for i in v.try_iter()? {
                    out.push(i?.extract::<String>()?);
                }
                Some(out)
            }
            _ => None,
        };
        if let Some(ref idv) = ids_vec {
            if idv.len() != text_vec.len() {
                return Err(PyValueError::new_err(format!(
                    "ids must be the same length as texts. Got {} ids and {} texts.",
                    idv.len(),
                    text_vec.len()
                )));
            }
        }
        let vectors = self.embed_documents_vec(py, &text_vec)?;
        let mut result_ids = Vec::new();
        for (i, text) in text_vec.into_iter().enumerate() {
            let id = ids_vec
                .as_ref()
                .and_then(|v| v.get(i).cloned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let metadata = match &md_list {
                Some(list) => {
                    if let Some(m) = list.get(i) {
                        let d = m
                            .cast::<PyDict>()
                            .map_err(|_| PyTypeError::new_err("metadata must be a dict"))?;
                        d.copy()?.unbind()
                    } else {
                        PyDict::new(py).unbind()
                    }
                }
                None => PyDict::new(py).unbind(),
            };
            let vector = vectors.get(i).cloned().unwrap_or_default();
            result_ids.push(id.clone());
            if let Some(existing) = self.entries.iter_mut().find(|e| e.id == id) {
                existing.vector = vector;
                existing.text = text;
                existing.metadata = metadata;
            } else {
                self.entries.push(Entry {
                    id,
                    vector,
                    text,
                    metadata,
                });
            }
        }
        Ok(result_ids)
    }

    fn add_documents_impl(
        &mut self,
        py: Python<'_>,
        documents: &Bound<'_, PyAny>,
        ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let mut texts: Vec<String> = Vec::new();
        let mut metas: Vec<Py<PyDict>> = Vec::new();
        let mut doc_ids: Vec<Option<String>> = Vec::new();
        for doc in documents.try_iter()? {
            let doc = doc?;
            texts.push(document_page_content(py, &doc)?);
            let md = document_metadata(py, &doc)?;
            metas.push(md.unbind());
            doc_ids.push(document_id(&doc)?);
        }
        let mut chosen_ids: Vec<String> = Vec::new();
        if let Some(id_obj) = ids {
            if !id_obj.is_none() {
                for i in id_obj.try_iter()? {
                    chosen_ids.push(i?.extract::<String>()?);
                }
                if chosen_ids.len() != texts.len() {
                    return Err(PyValueError::new_err(format!(
                        "ids must be the same length as texts. Got {} ids and {} texts.",
                        chosen_ids.len(),
                        texts.len()
                    )));
                }
            }
        }
        let vectors = self.embed_documents_vec(py, &texts)?;
        let mut out_ids = Vec::new();
        for (i, text) in texts.into_iter().enumerate() {
            let id = if !chosen_ids.is_empty() {
                chosen_ids[i].clone()
            } else {
                doc_ids
                    .get(i)
                    .and_then(|x| x.clone())
                    .unwrap_or_else(|| Uuid::new_v4().to_string())
            };
            let metadata = metas[i].bind(py).copy()?.unbind();
            let vector = vectors.get(i).cloned().unwrap_or_default();
            out_ids.push(id.clone());
            if let Some(existing) = self.entries.iter_mut().find(|e| e.id == id) {
                existing.vector = vector;
                existing.text = text;
                existing.metadata = metadata;
            } else {
                self.entries.push(Entry {
                    id,
                    vector,
                    text,
                    metadata,
                });
            }
        }
        Ok(out_ids)
    }

    fn make_document<'py>(
        &self,
        py: Python<'py>,
        entry: &Entry,
    ) -> PyResult<Bound<'py, PyAny>> {
        let doc = new_document_with(
            py,
            &entry.text,
            entry.metadata.bind(py),
            Some(entry.id.clone()),
        )?;
        Ok(doc.into_bound(py).into_any())
    }

    fn filter_entries(
        &self,
        py: Python<'_>,
        filter: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<usize>> {
        let mut indices: Vec<usize> = Vec::new();
        for (i, entry) in self.entries.iter().enumerate() {
            let keep = match filter {
                None => true,
                Some(f) if f.is_none() => true,
                Some(f) => {
                    if f.is_callable() {
                        let doc = self.make_document(py, entry)?;
                        f.call1((doc,))?.is_truthy()?
                    } else if let Ok(fd) = f.cast::<PyDict>() {
                        let md = entry.metadata.bind(py);
                        let mut ok = true;
                        for (k, v) in fd.iter() {
                            match md.get_item(&k)? {
                                Some(mv) => {
                                    if !mv.eq(&v)? {
                                        ok = false;
                                        break;
                                    }
                                }
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        ok
                    } else {
                        return Err(PyTypeError::new_err(
                            "filter must be a callable or dict",
                        ));
                    }
                }
            };
            if keep {
                indices.push(i);
            }
        }
        Ok(indices)
    }

    fn search_with_score_by_vector(
        &self,
        py: Python<'_>,
        vector: &[f64],
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let indices = self.filter_entries(py, filter)?;
        let mut scored: Vec<(usize, f64)> = indices
            .into_iter()
            .map(|i| {
                let score = cosine_similarity(vector, &self.entries[i].vector);
                (i, score)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let out = PyList::empty(py);
        for (i, score) in scored.into_iter().take(k) {
            let entry = &self.entries[i];
            let doc_obj = new_document_with(
                py,
                &entry.text,
                entry.metadata.bind(py),
                Some(entry.id.clone()),
            )?;
            let doc_any = doc_obj.into_bound(py).into_any();
            let score_any = score.into_pyobject(py)?.into_any();
            let pair = PyTuple::new(py, [doc_any, score_any])?;
            out.append(pair)?;
        }
        Ok(out.unbind().into_any())
    }

    fn mmr_by_vector(
        &self,
        py: Python<'_>,
        vector: &[f64],
        k: usize,
        fetch_k: usize,
        lambda_mult: f64,
        filter: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let indices = self.filter_entries(py, filter)?;
        let mut scored: Vec<(usize, f64)> = indices
            .into_iter()
            .map(|i| (i, cosine_similarity(vector, &self.entries[i].vector)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(fetch_k.max(k));
        let out = PyList::empty(py);
        if scored.is_empty() || k == 0 {
            return Ok(out.unbind().into_any());
        }
        let mut selected: Vec<usize> = Vec::new();
        let mut remaining = scored;
        if !remaining.is_empty() {
            let first = remaining.remove(0);
            selected.push(first.0);
        }
        while selected.len() < k && !remaining.is_empty() {
            let mut best_pos = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for (pos, (idx, sim)) in remaining.iter().enumerate() {
                let mut max_sim = f64::NEG_INFINITY;
                for sel in &selected {
                    let s = cosine_similarity(
                        &self.entries[*idx].vector,
                        &self.entries[*sel].vector,
                    );
                    if s > max_sim {
                        max_sim = s;
                    }
                }
                if !max_sim.is_finite() {
                    max_sim = 0.0;
                }
                let mmr = lambda_mult * sim - (1.0 - lambda_mult) * max_sim;
                if mmr > best_score {
                    best_score = mmr;
                    best_pos = pos;
                }
            }
            let chosen = remaining.remove(best_pos);
            selected.push(chosen.0);
        }
        for idx in selected {
            let entry = &self.entries[idx];
            let doc = new_document_with(
                py,
                &entry.text,
                entry.metadata.bind(py),
                Some(entry.id.clone()),
            )?;
            out.append(doc)?;
        }
        Ok(out.unbind().into_any())
    }
}

fn extract_embedding_arg<'py>(
    embedding: Option<&Bound<'py, PyAny>>,
) -> Option<Py<PyAny>> {
    match embedding {
        Some(e) if !e.is_none() => Some(e.clone().unbind()),
        _ => None,
    }
}

#[pymethods]
impl VectorStore {
    #[new]
    #[pyo3(signature = (embedding=None, **kwargs))]
    fn new(
        embedding: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let _ = kwargs;
        Ok(VectorStore {
            embedding: extract_embedding_arg(embedding),
            entries: Vec::new(),
        })
    }

    #[getter]
    fn embedding<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        match &self.embedding {
            Some(e) => e.clone_ref(py),
            None => py.None(),
        }
    }

    #[setter]
    fn set_embedding(&mut self, value: Option<Py<PyAny>>) {
        self.embedding = value;
    }

    #[getter]
    fn embeddings<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        match &self.embedding {
            Some(e) => e.clone_ref(py),
            None => py.None(),
        }
    }

    #[getter]
    fn store<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for e in &self.entries {
            let item = PyDict::new(py);
            item.set_item("id", &e.id)?;
            item.set_item("vector", &e.vector)?;
            item.set_item("text", &e.text)?;
            item.set_item("metadata", e.metadata.bind(py).copy()?)?;
            d.set_item(&e.id, item)?;
        }
        Ok(d)
    }

    fn __len__(&self) -> usize {
        self.entries.len()
    }

    #[pyo3(signature = (texts, metadatas=None, ids=None, **kwargs))]
    fn add_texts(
        &mut self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        metadatas: Option<&Bound<'_, PyAny>>,
        ids: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<String>> {
        let _ = kwargs;
        self.add_texts_impl(py, texts, metadatas, ids)
    }

    #[pyo3(signature = (documents, ids=None, **kwargs))]
    fn add_documents(
        &mut self,
        py: Python<'_>,
        documents: &Bound<'_, PyAny>,
        ids: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<String>> {
        let _ = kwargs;
        self.add_documents_impl(py, documents, ids)
    }

    #[pyo3(signature = (documents, ids=None, **kwargs))]
    fn aadd_documents<'py>(
        &mut self,
        py: Python<'py>,
        documents: &Bound<'py, PyAny>,
        ids: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = kwargs;
        let res = self.add_documents_impl(py, documents, ids)?;
        ready_future(py, PyList::new(py, res)?.unbind().into_any())
    }

    #[pyo3(signature = (texts, metadatas=None, ids=None, **kwargs))]
    fn aadd_texts<'py>(
        &mut self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        metadatas: Option<&Bound<'py, PyAny>>,
        ids: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = kwargs;
        let res = self.add_texts_impl(py, texts, metadatas, ids)?;
        ready_future(py, PyList::new(py, res)?.unbind().into_any())
    }

    #[pyo3(signature = (ids=None, **kwargs))]
    fn delete(
        &mut self,
        ids: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let _ = kwargs;
        if let Some(id_obj) = ids {
            if !id_obj.is_none() {
                let mut to_remove = Vec::new();
                for i in id_obj.try_iter()? {
                    to_remove.push(i?.extract::<String>()?);
                }
                self.entries.retain(|e| !to_remove.contains(&e.id));
            }
        }
        Ok(())
    }

    #[pyo3(signature = (ids=None, **kwargs))]
    fn adelete<'py>(
        &mut self,
        py: Python<'py>,
        ids: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = kwargs;
        self.delete(ids, None)?;
        ready_future(py, py.None())
    }

    #[pyo3(signature = (ids))]
    fn get_by_ids(&self, py: Python<'_>, ids: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let out = PyList::empty(py);
        for id in ids.try_iter()? {
            let id: String = id?.extract()?;
            if let Some(e) = self.entries.iter().find(|e| e.id == id) {
                let doc = new_document_with(
                    py,
                    &e.text,
                    e.metadata.bind(py),
                    Some(e.id.clone()),
                )?;
                out.append(doc)?;
            }
        }
        Ok(out.unbind().into_any())
    }

    fn aget_by_ids<'py>(
        &self,
        py: Python<'py>,
        ids: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.get_by_ids(py, ids)?;
        ready_future(py, res)
    }

    #[pyo3(signature = (embedding, k=4, filter=None, **kwargs))]
    fn similarity_search_with_score_by_vector(
        &self,
        py: Python<'_>,
        embedding: &Bound<'_, PyAny>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = kwargs;
        let vec = extract_vector(embedding)?;
        self.search_with_score_by_vector(py, &vec, k, filter)
    }

    #[pyo3(signature = (embedding, k=4, filter=None, **kwargs))]
    fn similarity_search_by_vector(
        &self,
        py: Python<'_>,
        embedding: &Bound<'_, PyAny>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let pairs = self.similarity_search_with_score_by_vector(
            py,
            embedding,
            k,
            filter,
            kwargs,
        )?;
        let out = PyList::empty(py);
        for p in pairs.bind(py).try_iter()? {
            let t = p?;
            let tup = t.cast::<PyTuple>()?;
            out.append(tup.get_item(0)?)?;
        }
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (query, k=4, **kwargs))]
    fn similarity_search_with_score(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let vec = self.embed_query_vec(py, query)?;
        let filter = kwargs.and_then(|d| d.get_item("filter").ok().flatten());
        self.search_with_score_by_vector(py, &vec, k, filter.as_ref())
    }

    #[pyo3(signature = (query, k=4, **kwargs))]
    fn similarity_search(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let pairs = self.similarity_search_with_score(py, query, k, kwargs)?;
        let out = PyList::empty(py);
        for p in pairs.bind(py).try_iter()? {
            let t = p?;
            let tup = t.cast::<PyTuple>()?;
            out.append(tup.get_item(0)?)?;
        }
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (query, k=4, **kwargs))]
    fn asimilarity_search_with_score<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        k: usize,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.similarity_search_with_score(py, query, k, kwargs)?;
        ready_future(py, res)
    }

    #[pyo3(signature = (query, k=4, **kwargs))]
    fn asimilarity_search<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        k: usize,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.similarity_search(py, query, k, kwargs)?;
        ready_future(py, res)
    }

    #[pyo3(signature = (embedding, k=4, **kwargs))]
    fn asimilarity_search_by_vector<'py>(
        &self,
        py: Python<'py>,
        embedding: &Bound<'py, PyAny>,
        k: usize,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.similarity_search_by_vector(py, embedding, k, None, kwargs)?;
        ready_future(py, res)
    }

    #[pyo3(signature = (search_kwargs=None, **kwargs))]
    fn as_retriever<'py>(
        slf: &Bound<'py, Self>,
        search_kwargs: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let sk = match search_kwargs {
            Some(s) if !s.is_none() => s
                .cast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("search_kwargs must be a dict"))?
                .copy()?,
            _ => PyDict::new(py),
        };
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                if k.extract::<String>().ok().as_deref() == Some("search_kwargs") {
                    if let Ok(d) = v.cast::<PyDict>() {
                        for (kk, vv) in d.iter() {
                            sk.set_item(kk, vv)?;
                        }
                    }
                } else if k.extract::<String>().ok().as_deref() == Some("search_type") {
                    // accept and ignore unsupported search_type
                } else {
                    sk.set_item(k, v)?;
                }
            }
        }
        let obj = Py::new(
            py,
            VectorStoreRetriever {
                vectorstore: slf.clone().unbind(),
                search_kwargs: sk.unbind(),
            },
        )?;
        Ok(obj.into_any())
    }

    #[pyo3(signature = (embedding, k=4, fetch_k=20, lambda_mult=0.5, filter=None, **kwargs))]
    fn max_marginal_relevance_search_by_vector(
        &self,
        py: Python<'_>,
        embedding: &Bound<'_, PyAny>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f64,
        filter: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = kwargs;
        let vec = extract_vector(embedding)?;
        self.mmr_by_vector(py, &vec, k, fetch_k, lambda_mult, filter)
    }

    #[pyo3(signature = (query, k=4, fetch_k=20, lambda_mult=0.5, **kwargs))]
    fn max_marginal_relevance_search(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda_mult: f64,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let vec = self.embed_query_vec(py, query)?;
        let filter = kwargs.and_then(|d| d.get_item("filter").ok().flatten());
        self.mmr_by_vector(py, &vec, k, fetch_k, lambda_mult, filter.as_ref())
    }

    #[pyo3(signature = (query, k=4, fetch_k=20, lambda_mult=0.5, **kwargs))]
    fn amax_marginal_relevance_search<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda_mult: f64,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res =
            self.max_marginal_relevance_search(py, query, k, fetch_k, lambda_mult, kwargs)?;
        ready_future(py, res)
    }

    #[pyo3(signature = (embedding, k=4, fetch_k=20, lambda_mult=0.5, filter=None, **kwargs))]
    fn amax_marginal_relevance_search_by_vector<'py>(
        &self,
        py: Python<'py>,
        embedding: &Bound<'py, PyAny>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f64,
        filter: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.max_marginal_relevance_search_by_vector(
            py,
            embedding,
            k,
            fetch_k,
            lambda_mult,
            filter,
            kwargs,
        )?;
        ready_future(py, res)
    }

    fn dump(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        let store = self.store(py)?;
        let json = py.import("json")?;
        let kw = PyDict::new(py);
        kw.set_item("indent", 2)?;
        let text: String = json.call_method("dumps", (store,), Some(&kw))?.extract()?;
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        std::fs::write(path, text)
            .map_err(|e| PyValueError::new_err(format!("failed to write store: {e}")))
    }

    #[classmethod]
    #[pyo3(signature = (path, embedding=None, **kwargs))]
    fn load(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        path: &str,
        embedding: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| PyValueError::new_err(format!("failed to read store: {e}")))?;
        let json = py.import("json")?;
        let data = json.call_method1("loads", (text,))?;
        let d = PyDict::new(py);
        if let Some(e) = embedding {
            d.set_item("embedding", e)?;
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        let obj = cls.call((), Some(&d))?;
        let vs = obj.cast::<VectorStore>()?;
        let data_dict = data.cast::<PyDict>()?;
        let mut new_entries: Vec<Entry> = Vec::new();
        for (_, val) in data_dict.iter() {
            let item = val.cast::<PyDict>()?;
            let id = item
                .get_item("id")?
                .and_then(|v| v.extract::<String>().ok())
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let text_val = item
                .get_item("text")?
                .and_then(|v| v.extract::<String>().ok())
                .unwrap_or_default();
            let vector = match item.get_item("vector")? {
                Some(v) => extract_vector(&v)?,
                None => Vec::new(),
            };
            let metadata = match item.get_item("metadata")? {
                Some(v) => v
                    .cast::<PyDict>()
                    .map(|m| m.copy().map(|c| c.unbind()))
                    .unwrap_or_else(|_| Ok(PyDict::new(py).unbind()))?,
                None => PyDict::new(py).unbind(),
            };
            new_entries.push(Entry {
                id,
                vector,
                text: text_val,
                metadata,
            });
        }
        vs.borrow_mut().entries = new_entries;
        Ok(obj.unbind())
    }

    #[classmethod]
    #[pyo3(signature = (texts, embedding, metadatas=None, ids=None, **kwargs))]
    fn from_texts(
        cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        embedding: &Bound<'_, PyAny>,
        metadatas: Option<&Bound<'_, PyAny>>,
        ids: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("embedding", embedding)?;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        let obj = cls.call((), Some(&d))?;
        let ad = PyDict::new(py);
        if let Some(m) = metadatas {
            ad.set_item("metadatas", m)?;
        }
        if let Some(i) = ids {
            ad.set_item("ids", i)?;
        }
        obj.call_method("add_texts", (texts,), Some(&ad))?;
        Ok(obj.unbind())
    }

    #[classmethod]
    #[pyo3(signature = (documents, embedding, ids=None, **kwargs))]
    fn from_documents(
        cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        documents: &Bound<'_, PyAny>,
        embedding: &Bound<'_, PyAny>,
        ids: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("embedding", embedding)?;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                d.set_item(k, v)?;
            }
        }
        let obj = cls.call((), Some(&d))?;
        let ad = PyDict::new(py);
        if let Some(i) = ids {
            ad.set_item("ids", i)?;
        }
        obj.call_method("add_documents", (documents,), Some(&ad))?;
        Ok(obj.unbind())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> String {
        format!(
            "{}(store_size={})",
            slf.get_type().name().map(|n| n.to_string()).unwrap_or_default(),
            slf.borrow().entries.len()
        )
    }
}

#[pymethods]
impl InMemoryVectorStore {
    #[new]
    #[pyo3(signature = (embedding=None, **kwargs))]
    fn new(
        embedding: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let _ = kwargs;
        Ok(
            PyClassInitializer::from(VectorStore {
                embedding: extract_embedding_arg(embedding),
                entries: Vec::new(),
            })
            .add_subclass(InMemoryVectorStore {}),
        )
    }
}

// ---------------------------------------------------------------------------
// VectorStoreRetriever
// ---------------------------------------------------------------------------

#[pyclass(module = "fast_langchain.vectorstores")]
pub struct VectorStoreRetriever {
    vectorstore: Py<VectorStore>,
    search_kwargs: Py<PyDict>,
}

impl VectorStoreRetriever {
    fn retrieve(
        &self,
        py: Python<'_>,
        query: &str,
        extra_kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let kwargs = self.search_kwargs.bind(py).copy()?;
        if let Some(ek) = extra_kwargs {
            for (k, v) in ek.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        let k = kwargs
            .get_item("k")?
            .and_then(|v| v.extract::<usize>().ok())
            .unwrap_or(4);
        let vs = self.vectorstore.bind(py).borrow();
        vs.similarity_search(py, query, k, Some(&kwargs))
    }
}

fn extract_query(input: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(d) = input.cast::<PyDict>() {
        if let Some(q) = d.get_item("query")? {
            return Ok(q.str()?.to_string_lossy().to_string());
        }
        if let Some(q) = d.get_item("question")? {
            return Ok(q.str()?.to_string_lossy().to_string());
        }
    }
    if let Ok(s) = input.extract::<String>() {
        return Ok(s);
    }
    Ok(input.str()?.to_string_lossy().to_string())
}

#[pymethods]
impl VectorStoreRetriever {
    #[new]
    #[pyo3(signature = (vectorstore, search_kwargs=None))]
    fn new(
        py: Python<'_>,
        vectorstore: Py<VectorStore>,
        search_kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let sk = match search_kwargs {
            Some(s) if !s.is_none() => s
                .cast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("search_kwargs must be a dict"))?
                .copy()?
                .unbind(),
            _ => PyDict::new(py).unbind(),
        };
        Ok(VectorStoreRetriever {
            vectorstore,
            search_kwargs: sk,
        })
    }

    #[getter]
    fn vectorstore<'py>(&self, py: Python<'py>) -> Py<VectorStore> {
        self.vectorstore.clone_ref(py)
    }

    #[getter]
    fn search_kwargs<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.search_kwargs.bind(py).clone()
    }

    #[setter]
    fn set_search_kwargs(&mut self, value: Py<PyDict>) {
        self.search_kwargs = value;
    }

    #[pyo3(signature = (query, **kwargs))]
    fn get_relevant_documents(
        &self,
        py: Python<'_>,
        query: &str,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        self.retrieve(py, query, kwargs)
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn invoke(
        &self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = config;
        let query = extract_query(input)?;
        self.retrieve(py, &query, kwargs)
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
        let _ = (config, return_exceptions);
        let out = PyList::empty(py);
        for inp in inputs.try_iter()? {
            let inp = inp?;
            let query = extract_query(&inp)?;
            out.append(self.retrieve(py, &query, kwargs)?)?;
        }
        Ok(out.unbind().into_any())
    }

    #[pyo3(signature = (input, config=None, **kwargs))]
    fn ainvoke<'py>(
        &self,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let res = self.invoke(py, input, config, kwargs)?;
        ready_future(py, res)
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
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VectorStore>()?;
    m.add_class::<InMemoryVectorStore>()?;
    m.add_class::<VectorStoreRetriever>()?;
    Ok(())
}
