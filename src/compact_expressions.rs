//! Polars expression plugins for `BinaryHashSet` and `Hash128Set`.
//!
//! All kernels accept one or more key columns (see `keys::for_each_key`).

use crate::compact::{KeySet, Registry, BINARY_SETS, HASH128_SETS};
use crate::keys::{for_each_key, NullPolicy};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

/// Kwargs shared by all compact-set expressions.
#[derive(Deserialize)]
struct KeySetKwargs {
    set_id: u64,
    nulls: NullPolicy,
}

/// Row-by-row insert. True if the key was newly inserted, so in-batch duplicates
/// are detected. Null (ignored) rows return null.
fn update_bool_impl<T: KeySet>(
    inputs: &[Series],
    kwargs: KeySetKwargs,
    registry: &Registry<T>,
) -> PolarsResult<Series> {
    let set = registry.lookup(kwargs.set_id)?;
    let mut guard = set.write().map_err(|e| {
        PolarsError::ComputeError(format!("Failed to acquire write lock: {}", e).into())
    })?;
    let mut out = BooleanChunkedBuilder::new(inputs[0].name().clone(), inputs[0].len());
    for_each_key(inputs, kwargs.nulls, |key| {
        out.append_option(key.map(|key| guard.insert_key(key)));
    })?;
    Ok(out.finish().into_series())
}

/// Bulk insert; returns a null series.
fn update_impl<T: KeySet>(
    inputs: &[Series],
    kwargs: KeySetKwargs,
    registry: &Registry<T>,
) -> PolarsResult<Series> {
    let set = registry.lookup(kwargs.set_id)?;
    let mut guard = set.write().map_err(|e| {
        PolarsError::ComputeError(format!("Failed to acquire write lock: {}", e).into())
    })?;
    for_each_key(inputs, kwargs.nulls, |key| {
        if let Some(key) = key {
            guard.insert_key(key);
        }
    })?;
    Ok(Series::new_null(inputs[0].name().clone(), inputs[0].len()))
}

/// Read-only membership test; `negate` gives `not_in`.
fn contains_impl<T: KeySet>(
    inputs: &[Series],
    kwargs: KeySetKwargs,
    registry: &Registry<T>,
    negate: bool,
) -> PolarsResult<Series> {
    let set = registry.lookup(kwargs.set_id)?;
    let guard = set.read().map_err(|e| {
        PolarsError::ComputeError(format!("Failed to acquire read lock: {}", e).into())
    })?;
    let mut out = BooleanChunkedBuilder::new(inputs[0].name().clone(), inputs[0].len());
    for_each_key(inputs, kwargs.nulls, |key| {
        out.append_option(key.map(|key| guard.contains_key(key) != negate));
    })?;
    Ok(out.finish().into_series())
}

#[polars_expr(output_type=Boolean)]
fn binary_update_bool(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    update_bool_impl(inputs, kwargs, &BINARY_SETS)
}

#[polars_expr(output_type=Null)]
fn binary_update(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    update_impl(inputs, kwargs, &BINARY_SETS)
}

#[polars_expr(output_type=Boolean)]
fn binary_is_in(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    contains_impl(inputs, kwargs, &BINARY_SETS, false)
}

#[polars_expr(output_type=Boolean)]
fn binary_not_in(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    contains_impl(inputs, kwargs, &BINARY_SETS, true)
}

#[polars_expr(output_type=Boolean)]
fn hash128_update_bool(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    update_bool_impl(inputs, kwargs, &HASH128_SETS)
}

#[polars_expr(output_type=Null)]
fn hash128_update(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    update_impl(inputs, kwargs, &HASH128_SETS)
}

#[polars_expr(output_type=Boolean)]
fn hash128_is_in(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    contains_impl(inputs, kwargs, &HASH128_SETS, false)
}

#[polars_expr(output_type=Boolean)]
fn hash128_not_in(inputs: &[Series], kwargs: KeySetKwargs) -> PolarsResult<Series> {
    contains_impl(inputs, kwargs, &HASH128_SETS, true)
}
