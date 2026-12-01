"""Polars plugin exposing PlHashSet for efficient filtering with persistent sets.

This plugin provides:
- `StringHashSet`: A Python-accessible wrapper around Polars' PlHashSet<String>
- Expression namespace `hashfilter` with filtering methods

Example usage for deduplication across LazyFrames:
    ```python
    import polars as pl
    from polars_hashfilter import StringHashSet

    # Create a persistent set to track seen values
    seen = StringHashSet()

    for lf in lazy_frames:
        # Keep only rows we haven't seen before, and remember them
        df = lf.filter(pl.col("id").hashfilter.not_in_and_update(seen)).collect()
        process(df)
    ```

Memory-compact sets for exact streaming uniqueness over one or more key columns
of any dtype:
- `BinaryHashSet`: exact set of (row-encoded) byte keys in a paged arena
- `Hash128Set`: set of 128-bit xxh3 key hashes (~16 B/key, negligible collisions)

    ```python
    from polars_hashfilter import Hash128Set, update_bool

    seen = Hash128Set.with_capacity(100_000_000)
    has_duplicates = lf.select(
        (~update_bool(["sample", "gene"], seen)).any()
    ).collect(engine="streaming").item()
    ```
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import polars as pl
from polars.plugins import register_plugin_function

from polars_hashfilter._internal import BinaryHashSet, Hash128Set, StringHashSet
from polars_hashfilter._internal import __version__ as __version__

if TYPE_CHECKING:
    from polars._typing import IntoExpr

__all__ = [
    "AnyHashSet",
    "BinaryHashSet",
    "Hash128Set",
    "NullPolicy",
    "StringHashSet",
    "__version__",
    "is_in_hashset",
    "not_in_hashset",
    "not_in_and_update",
    "not_in_and_update_rowwise",
    "update",
    "update_chain",
    "update_bool",
]

PLUGIN_PATH = Path(__file__).parent

AnyHashSet: TypeAlias = StringHashSet | BinaryHashSet | Hash128Set
NullPolicy: TypeAlias = Literal["equal", "ignore"]

_COMPACT_PREFIX: dict[type, str] = {BinaryHashSet: "binary", Hash128Set: "hash128"}
_COMPACT_FUNCTIONS = {
    "is_in_hashset": "is_in",
    "not_in_hashset": "not_in",
    "not_in_and_update_rowwise": "update_bool",
    "update": "update",
    "update_bool": "update_bool",
}


def _register(expr: IntoExpr, hashset: StringHashSet, function_name: str) -> pl.Expr:
    def keep_alive(series: pl.Series) -> pl.Series:
        # A pure identity UDF keeps the owner alive through Rust plan clones.
        _ = hashset
        return series

    if isinstance(expr, pl.Expr):
        input_expr = expr
    elif isinstance(expr, str):
        input_expr = pl.col(expr)
    else:
        input_expr = pl.lit(expr)
    owned_input = input_expr.map_batches(
        keep_alive,
        return_dtype=pl.self_dtype(),
        is_elementwise=True,
    )
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name=function_name,
        args=owned_input,
        kwargs={"set_id": hashset._id()},
        is_elementwise=True,
        is_deterministic=False,
    )


def _to_expr(expr: IntoExpr) -> pl.Expr:
    if isinstance(expr, pl.Expr):
        return expr
    if isinstance(expr, str):
        return pl.col(expr)
    return pl.lit(expr)


def _register_keys(
    exprs: IntoExpr | Sequence[IntoExpr],
    hashset: BinaryHashSet | Hash128Set,
    function_name: str,
    nulls: NullPolicy,
) -> pl.Expr:
    def keep_alive(series: pl.Series) -> pl.Series:
        # A pure identity UDF keeps the owner alive through Rust plan clones.
        _ = hashset
        return series

    if isinstance(exprs, (list, tuple)):
        inputs = [_to_expr(e) for e in exprs]
    else:
        inputs = [_to_expr(exprs)]
    if not inputs:
        raise ValueError("at least one key column is required")
    inputs[0] = inputs[0].map_batches(
        keep_alive,
        return_dtype=pl.self_dtype(),
        is_elementwise=True,
    )
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name=function_name,
        args=inputs,
        kwargs={"set_id": hashset._id(), "nulls": nulls},
        is_elementwise=True,
        is_deterministic=False,
    )


def _dispatch(
    expr: IntoExpr | Sequence[IntoExpr],
    hashset: AnyHashSet,
    function_name: str,
    nulls: NullPolicy | None,
) -> pl.Expr:
    if isinstance(hashset, StringHashSet):
        if isinstance(expr, (list, tuple)):
            raise TypeError(
                "StringHashSet supports a single string column; use BinaryHashSet "
                "or Hash128Set for multi-column keys"
            )
        if nulls not in (None, "ignore"):
            raise ValueError('StringHashSet always ignores nulls (nulls="ignore")')
        return _register(expr, hashset, function_name)
    prefix = _COMPACT_PREFIX.get(type(hashset))
    if prefix is None:
        raise TypeError(f"unsupported hash set type: {type(hashset).__name__}")
    suffix = _COMPACT_FUNCTIONS.get(function_name)
    if suffix is None:
        raise TypeError(f"{function_name} is only supported for StringHashSet")
    nulls = "equal" if nulls is None else nulls
    if nulls not in ("equal", "ignore"):
        raise ValueError(f'nulls must be "equal" or "ignore", got {nulls!r}')
    return _register_keys(expr, hashset, f"{prefix}_{suffix}", nulls)


def is_in_hashset(
    expr: IntoExpr | Sequence[IntoExpr],
    hashset: AnyHashSet,
    *,
    nulls: NullPolicy | None = None,
) -> pl.Expr:
    """Check if values exist in the StringHashSet.

    Args:
        expr: The expression to filter (must be string type). For `BinaryHashSet`
            and `Hash128Set`: one or more key expressions of any dtype.
        hashset: The StringHashSet to check against
        nulls: Compact sets only. "equal" (default): null is a key value;
            "ignore": rows with a null key column return null.

    Returns:
        Boolean expression where True indicates the value exists in the set
    """
    return _dispatch(expr, hashset, "is_in_hashset", nulls)


def not_in_hashset(
    expr: IntoExpr | Sequence[IntoExpr],
    hashset: AnyHashSet,
    *,
    nulls: NullPolicy | None = None,
) -> pl.Expr:
    """Check if values do NOT exist in the StringHashSet.

    Args:
        expr: The expression to filter (must be string type). For `BinaryHashSet`
            and `Hash128Set`: one or more key expressions of any dtype.
        hashset: The StringHashSet to check against
        nulls: Compact sets only. "equal" (default): null is a key value;
            "ignore": rows with a null key column return null.

    Returns:
        Boolean expression where True indicates the value does NOT exist in the set
    """
    return _dispatch(expr, hashset, "not_in_hashset", nulls)


def not_in_and_update(expr: IntoExpr, hashset: StringHashSet) -> pl.Expr:
    """Check if values do NOT exist in the set, then add them to the set.

    This implements an "anti-join with update" pattern - perfect for
    deduplication across multiple LazyFrames.

    **Batch Semantics**: All rows are evaluated against the initial set state
    BEFORE any values are inserted. For duplicates within a batch, all instances
    return True.

    ⚠️ **Streaming Mode Warning**:
    In streaming mode (`collect(engine="streaming")`), Polars processes data in
    chunks. Each chunk triggers a separate expression call, meaning:
    - Batch semantics only apply WITHIN each chunk
    - Across chunk boundaries, values from previous chunks are already in the set
    - For large data, this effectively behaves like `not_in_and_update_rowwise`
      at chunk boundaries

    **Recommended patterns for streaming:**
    - Use `not_in_and_update_rowwise` for consistent row-by-row deduplication
    - OR use `not_in_hashset` for lookup + separate `update` call for explicit control

    Args:
        expr: The expression to filter (must be string type)
        hashset: The StringHashSet to check against and update

    Returns:
        Boolean expression where True indicates the value was NOT in the set
        (and has now been added to it)
    """
    return _dispatch(expr, hashset, "not_in_and_update", None)


def not_in_and_update_rowwise(
    expr: IntoExpr | Sequence[IntoExpr],
    hashset: AnyHashSet,
    *,
    nulls: NullPolicy | None = None,
) -> pl.Expr:
    """Check if values do NOT exist in the set, then add them (row-by-row evaluation).

    IMPORTANT: Uses row-by-row semantics where duplicates within the same batch
    are handled sequentially. The first occurrence returns True, subsequent
    duplicates return False.

    Parallel batches may run out of source order. This does not guarantee which
    source occurrence is retained; counts remain exact. The expression retains
    its set, including across repeated collects. Use fresh state for a new check.

    Example:
        Input: ["a", "b", "a"] with empty set
        - not_in_and_update: [True, True, True] (batch: all evaluated first)
        - not_in_and_update_rowwise: [True, True, False] (second "a" sees first)

    Use this when:
    - You have no duplicates within batches, OR
    - You explicitly want to keep only first occurrence of duplicates

    For `BinaryHashSet` and `Hash128Set` this is the same as `update_bool`.

    Args:
        expr: The expression to filter (must be string type). For `BinaryHashSet`
            and `Hash128Set`: one or more key expressions of any dtype.
        hashset: The StringHashSet to check against and update
        nulls: Compact sets only. "equal" (default): null is a key value;
            "ignore": rows with a null key column return null.

    Returns:
        Boolean expression where True indicates the value was NOT in the set
    """
    return _dispatch(expr, hashset, "not_in_and_update_rowwise", nulls)


def update(
    expr: IntoExpr | Sequence[IntoExpr],
    hashset: AnyHashSet,
    *,
    nulls: NullPolicy | None = None,
) -> pl.Expr:
    """Add all (non-null) string values from a Series to the StringHashSet.

    This is a write-only operation - no filtering, just bulk insert.
    Returns a null series (the expression produces no meaningful output).

    Use this for explicit control over when values are added to the set,
    especially in streaming scenarios where you want to separate lookup from update.

    Example:
        ```python
        seen = StringHashSet()
        # First: filter using read-only lookup
        filtered = df.filter(pl.col("id").hashfilter.not_in(seen))
        # Then: explicitly add the filtered values
        filtered.select(pl.col("id").hashfilter.update(seen))
        ```

    Args:
        expr: The expression containing values to add (must be string type).
            For `BinaryHashSet` and `Hash128Set`: one or more key expressions
            of any dtype.
        hashset: The StringHashSet to update
        nulls: Compact sets only. "equal" (default): null is a key value;
            "ignore": rows with a null key column are not inserted.

    Returns:
        Null series (side-effect only operation)
    """
    return _dispatch(expr, hashset, "update", nulls)


def update_chain(expr: IntoExpr, hashset: StringHashSet) -> pl.Expr:
    """Add all (non-null) string values from a Series to the StringHashSet.

    Returns the original input Series unchanged, allowing expression chaining.

    Example:
        ```python
        # Chain update with other operations
        df.select(pl.col("id").hashfilter.update_chain(seen).alias("processed_id"))
        ```

    Args:
        expr: The expression containing values to add (must be string type)
        hashset: The StringHashSet to update

    Returns:
        The original input Series unchanged
    """
    return _dispatch(expr, hashset, "update_chain", None)


def update_bool(
    expr: IntoExpr | Sequence[IntoExpr],
    hashset: AnyHashSet,
    *,
    nulls: NullPolicy | None = None,
) -> pl.Expr:
    """Add all (non-null) string values from a Series to the StringHashSet.

    Returns a boolean mask where True indicates the value was newly inserted
    (was not already in the set), and False indicates it was already present.
    Null values return null.

    Uses row-by-row evaluation, so duplicates within the same batch:
    - First occurrence: returns True (newly inserted)
    - Subsequent occurrences: return False (already present from earlier row)

    Parallel batch order does not guarantee the first source occurrence.
    Repeated collects reuse the set; construct fresh state for independent checks.

    Example:
        ```python
        seen = StringHashSet()
        df.select(pl.col("id").hashfilter.update_bool(seen).alias("was_new"))
        ```

    With `BinaryHashSet`/`Hash128Set`, keys can span several columns of any
    dtype, e.g. `update_bool(["sample", "gene"], Hash128Set())`. Under the
    default `nulls="equal"`, null is a key value and is inserted like any other.

    Args:
        expr: The expression containing values to add (must be string type).
            For `BinaryHashSet` and `Hash128Set`: one or more key expressions
            of any dtype.
        hashset: The StringHashSet to update
        nulls: Compact sets only. "equal" (default): null is a key value;
            "ignore": rows with a null key column return null, not inserted.

    Returns:
        Boolean expression where True indicates the value was newly inserted
    """
    return _dispatch(expr, hashset, "update_bool", nulls)


@pl.api.register_expr_namespace("hashfilter")
class HashFilterNameSpace:
    """Expression namespace for hashset filtering operations.

    Usage:
        ```python
        seen = StringHashSet()
        df.filter(pl.col("id").hashfilter.is_in(seen))
        df.filter(pl.col("id").hashfilter.not_in(seen))
        df.filter(pl.col("id").hashfilter.not_in_and_update(seen))

        # Compact sets accept any dtype; use pl.struct(...) for multi-column keys.
        keys = Hash128Set()
        df.select(pl.struct("a", "b").hashfilter.update_bool(keys))
        ```
    """

    def __init__(self, expr: pl.Expr):
        self._expr = expr

    def is_in(self, hashset: AnyHashSet, *, nulls: NullPolicy | None = None) -> pl.Expr:
        """Check if values exist in the StringHashSet.

        Args:
            hashset: The StringHashSet to check against

        Returns:
            Boolean expression where True indicates the value exists in the set
        """
        return is_in_hashset(self._expr, hashset, nulls=nulls)

    def not_in(
        self, hashset: AnyHashSet, *, nulls: NullPolicy | None = None
    ) -> pl.Expr:
        """Check if values do NOT exist in the StringHashSet.

        Args:
            hashset: The StringHashSet to check against

        Returns:
            Boolean expression where True indicates the value does NOT exist in the set
        """
        return not_in_hashset(self._expr, hashset, nulls=nulls)

    def not_in_and_update(self, hashset: StringHashSet) -> pl.Expr:
        """Check if values do NOT exist in the set, then add them.

        This implements an "anti-join with update" pattern - perfect for
        deduplication across multiple LazyFrames.

        **Batch Semantics**: Within each expression call, all lookups happen
        before any inserts.

        ⚠️ **Streaming Warning**: In streaming mode, each chunk is a separate
        expression call. Use `not_in_and_update_rowwise` for consistent behavior,
        or `not_in` + `update` for explicit control.

        Args:
            hashset: The StringHashSet to check against and update

        Returns:
            Boolean expression where True indicates the value was NOT in the set
            (and has now been added to it)
        """
        return not_in_and_update(self._expr, hashset)

    def not_in_and_update_rowwise(
        self, hashset: AnyHashSet, *, nulls: NullPolicy | None = None
    ) -> pl.Expr:
        """Check if values do NOT exist in the set, then add them (row-by-row).

        Row-by-row evaluation: duplicates within same batch are handled sequentially.
        First occurrence returns True, subsequent duplicates return False.

        Args:
            hashset: The StringHashSet to check against and update

        Returns:
            Boolean expression where True indicates the value was NOT in the set
        """
        return not_in_and_update_rowwise(self._expr, hashset, nulls=nulls)

    def update(
        self, hashset: AnyHashSet, *, nulls: NullPolicy | None = None
    ) -> pl.Expr:
        """Add all values to the StringHashSet.

        Write-only operation with no return value (null series).
        Use for explicit control over when values are added to the set.

        Args:
            hashset: The StringHashSet to update

        Returns:
            Null series (side-effect only operation)
        """
        return update(self._expr, hashset, nulls=nulls)

    def update_chain(self, hashset: StringHashSet) -> pl.Expr:
        """Add all values to the StringHashSet, returning the original Series.

        Allows chaining with other operations.

        Args:
            hashset: The StringHashSet to update

        Returns:
            The original input Series unchanged
        """
        return update_chain(self._expr, hashset)

    def update_bool(
        self, hashset: AnyHashSet, *, nulls: NullPolicy | None = None
    ) -> pl.Expr:
        """Add all values to the StringHashSet, returning insertion status.

        Row-by-row evaluation: returns True if value was newly inserted,
        False if already present.

        Args:
            hashset: The StringHashSet to update

        Returns:
            Boolean expression where True indicates newly inserted
        """
        return update_bool(self._expr, hashset, nulls=nulls)
