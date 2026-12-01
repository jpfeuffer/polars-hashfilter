//! Turn one or more key columns into per-row byte keys.
//!
//! A single `Binary`/`String` column uses its raw bytes. Any other input (several
//! columns, other dtypes, structs, lists, ...) is row-encoded with Polars' unordered
//! row encoding, which canonicalises floats (`-0.0 == +0.0`, all NaNs equal) and
//! encodes nulls, so `null == null`.

use polars::prelude::*;
use polars_core::chunked_array::ops::row_encode::encode_rows_unordered;
use serde::Deserialize;

/// How rows with null keys are treated.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum NullPolicy {
    /// Null is a value: `null == null` (and a null field inside a multi-column key
    /// is part of the key).
    Equal,
    /// Rows where any key column is null produce a null result and are not inserted.
    Ignore,
}

/// A single row key.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Key<'a> {
    /// The raw single-column key is null (only produced under `NullPolicy::Equal`).
    Null,
    Bytes(&'a [u8]),
}

/// Call `f` for every row. `None` means "skip this row" (null under
/// `NullPolicy::Ignore`); the result for that row should be null.
pub(crate) fn for_each_key<F>(inputs: &[Series], nulls: NullPolicy, mut f: F) -> PolarsResult<()>
where
    F: FnMut(Option<Key<'_>>),
{
    polars_ensure!(!inputs.is_empty(), ComputeError: "at least one key column is required");
    let len = inputs[0].len();
    for s in inputs {
        polars_ensure!(
            s.len() == len,
            ShapeMismatch: "key columns must have equal length, got {} and {}", len, s.len()
        );
    }

    if inputs.len() == 1 {
        let s = &inputs[0];
        let raw = match s.dtype() {
            DataType::Binary => Some(s.binary()?.clone()),
            DataType::String => Some(s.str()?.as_binary()),
            DataType::Null => Some(BinaryChunked::full_null(s.name().clone(), len)),
            _ => None,
        };
        if let Some(ca) = raw {
            for opt in ca.iter() {
                f(match (opt, nulls) {
                    (Some(v), _) => Some(Key::Bytes(v)),
                    (None, NullPolicy::Equal) => Some(Key::Null),
                    (None, NullPolicy::Ignore) => None,
                });
            }
            return Ok(());
        }
    }

    let columns: Vec<Column> = inputs.iter().map(|s| s.clone().into_column()).collect();
    let rows = encode_rows_unordered(&columns)?;

    match nulls {
        NullPolicy::Equal => {
            for opt in rows.iter() {
                f(opt.map(Key::Bytes));
            }
        }
        NullPolicy::Ignore => {
            let mut valid = inputs[0].is_not_null();
            for s in &inputs[1..] {
                valid = &valid & &s.is_not_null();
            }
            for (opt, ok) in rows.iter().zip(valid.iter()) {
                f(match ok {
                    Some(true) => opt.map(Key::Bytes),
                    _ => None,
                });
            }
        }
    }
    Ok(())
}
