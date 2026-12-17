use pyo3::prelude::*;

mod util;
mod exceptions;
mod messages;
mod documents;
mod prompt_values;
mod prompts;
mod runnables;
mod output_parsers;
mod text_splitters;
mod vectorstores;
mod globals;

#[pymodule]
fn _fast_langchain(m: &Bound<'_, PyModule>) -> PyResult<()> {
    exceptions::register(m)?;
    messages::register(m)?;
    documents::register(m)?;
    prompt_values::register(m)?;
    prompts::register(m)?;
    runnables::register(m)?;
    output_parsers::register(m)?;
    text_splitters::register(m)?;
    vectorstores::register(m)?;
    globals::register(m)?;
    Ok(())
}
