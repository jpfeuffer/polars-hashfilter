//! Polars plugin exposing PlHashSet for efficient filtering with persistent sets.
//!
//! This crate provides:
//! - `StringHashSet`: A Python-accessible wrapper around PlHashSet<String>
//! - `BinaryHashSet`: An exact, memory-compact set of (row-encoded) byte keys
//! - `Hash128Set`: A set of 128-bit key hashes (~16 B/key, negligible false positives)
//! - `is_in_hashset`: Filter rows where column values exist in the set
//! - `filter_and_update`: Filter rows and add non-matching values to the set (antijoin pattern)

mod compact;
mod compact_expressions;
mod expressions;
mod hashset;
mod keys;

use pyo3::prelude::*;

pub use compact::{BinaryHashSet, Hash128Set};
pub use hashset::StringHashSet;

#[pymodule]
fn _internal(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<StringHashSet>()?;
    m.add_class::<BinaryHashSet>()?;
    m.add_class::<Hash128Set>()?;
    Ok(())
}
