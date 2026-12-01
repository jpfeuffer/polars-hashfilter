"""Tests for the memory-compact key sets BinaryHashSet and Hash128Set."""

import gc
import random
import threading
import weakref

import polars as pl
import pytest

from polars.plugins import register_plugin_function

from polars_hashfilter import (
    PLUGIN_PATH,
    BinaryHashSet,
    Hash128Set,
    StringHashSet,
    is_in_hashset,
    not_in_and_update,
    not_in_and_update_rowwise,
    not_in_hashset,
    update,
    update_bool,
    update_chain,
)

SET_TYPES = [BinaryHashSet, Hash128Set]


@pytest.fixture(params=SET_TYPES, ids=lambda cls: cls.__name__)
def set_type(request):
    return request.param


def new_mask(df, keys, seen, **kwargs):
    return df.select(update_bool(keys, seen, **kwargs)).to_series().to_list()


class TestSetObject:
    def test_new_empty(self, set_type):
        seen = set_type()
        assert len(seen) == 0
        assert seen.is_empty()
        assert repr(seen) == f"{set_type.__name__}(len=0)"

    def test_insert_contains_bytes(self, set_type):
        seen = set_type()
        assert seen.insert(b"a")
        assert not seen.insert(b"a")
        assert seen.insert(b"")
        assert seen.insert(None)
        assert not seen.insert(None)
        assert seen.contains(b"a")
        assert seen.contains(b"")
        assert seen.contains(None)
        assert not seen.contains(b"b")
        assert len(seen) == 3

    def test_clear(self, set_type):
        seen = set_type()
        seen.insert(b"a")
        seen.insert(None)
        seen.clear()
        assert len(seen) == 0
        assert not seen.contains(b"a")
        assert not seen.contains(None)

    def test_with_capacity_does_not_reallocate(self, set_type):
        seen = set_type.with_capacity(10_000)
        table_bytes = seen.memory_usage()
        assert table_bytes > 10_000
        pl.DataFrame({"k": list(range(10_000))}).select(update("k", seen))
        assert len(seen) == 10_000
        if set_type is Hash128Set:
            assert seen.memory_usage() == table_bytes

    def test_reserve(self, set_type):
        seen = set_type()
        seen.insert(b"a")
        seen.reserve(1000)
        assert seen.memory_usage() > 1000
        assert seen.contains(b"a")

    def test_memory_usage_grows(self, set_type):
        seen = set_type()
        assert seen.memory_usage() == 0
        pl.DataFrame({"k": [f"key-{i}" for i in range(100_000)]}).select(
            update("k", seen)
        )
        assert len(seen) == 100_000
        per_key = seen.memory_usage() / len(seen)
        assert 16 < per_key < 64

    def test_raw_bytes_match_single_binary_and_string_columns(self, set_type):
        seen = set_type()
        seen.insert(b"x")
        df = pl.DataFrame({"s": ["x", "y"], "b": [b"x", b"y"]})
        assert df.select(is_in_hashset("s", seen)).to_series().to_list() == [
            True,
            False,
        ]
        assert df.select(is_in_hashset("b", seen)).to_series().to_list() == [
            True,
            False,
        ]


class TestUpdateBool:
    def test_in_batch_duplicates(self, set_type):
        df = pl.DataFrame({"k": ["a", "b", "a", "c", "b"]})
        seen = set_type()
        assert new_mask(df, "k", seen) == [True, True, False, True, False]
        assert len(seen) == 3
        assert new_mask(df, "k", seen) == [False] * 5

    def test_rowwise_alias(self, set_type):
        df = pl.DataFrame({"k": [1, 2, 1]})
        result = df.select(not_in_and_update_rowwise("k", set_type()))
        assert result.to_series().to_list() == [True, True, False]

    def test_namespace(self, set_type):
        df = pl.DataFrame({"k": [1, 2, 1]})
        seen = set_type()
        result = df.select(pl.col("k").hashfilter.update_bool(seen))
        assert result.to_series().to_list() == [True, True, False]
        assert df.select(pl.col("k").hashfilter.is_in(seen)).to_series().all()
        assert not df.select(pl.col("k").hashfilter.not_in(seen)).to_series().any()

    def test_matches_python_set(self, set_type):
        rng = random.Random(0)
        values = [rng.randrange(5_000) for _ in range(50_000)]
        seen_py: set[int] = set()
        expected = []
        for v in values:
            expected.append(v not in seen_py)
            seen_py.add(v)
        df = pl.DataFrame({"k": values, "s": [str(v) for v in values]})
        assert new_mask(df, ["k", "s"], set_type()) == expected
        assert new_mask(df, "s", set_type()) == expected

    @pytest.mark.parametrize(
        "values",
        [
            [1, 2, 1],
            [1.5, 2.5, 1.5],
            [True, False, True],
            [b"a", b"b", b"a"],
            [[1, 2], [2], [1, 2]],
            [{"x": 1, "y": "a"}, {"x": 1, "y": "b"}, {"x": 1, "y": "a"}],
        ],
    )
    def test_dtypes(self, set_type, values):
        df = pl.DataFrame({"k": values})
        assert new_mask(df, "k", set_type()) == [True, True, False]

    @pytest.mark.parametrize(
        "dtype",
        [
            pl.Int8,
            pl.UInt16,
            pl.Int128,
            pl.Date,
            pl.Datetime("us"),
            pl.Duration("ms"),
            pl.Decimal(10, 2),
            pl.Categorical,
            pl.Enum(["1", "2"]),
            pl.Array(pl.Int32, 2),
        ],
    )
    def test_extended_dtypes(self, set_type, dtype):
        if dtype == pl.Array(pl.Int32, 2):
            series = pl.Series([[1, 1], [2, 2], [1, 1]], dtype=dtype)
        elif dtype == pl.Categorical or isinstance(dtype, pl.Enum):
            series = pl.Series(["1", "2", "1"]).cast(dtype)
        else:
            series = pl.Series([1, 2, 1]).cast(dtype)
        df = pl.DataFrame({"k": series})
        assert new_mask(df, "k", set_type()) == [True, True, False]

    def test_multi_column_and_struct(self, set_type):
        df = pl.DataFrame({"a": [1, 1, 2, 1], "b": ["x", "y", "x", "x"]})
        expected = [True, True, True, False]
        assert new_mask(df, ["a", "b"], set_type()) == expected
        assert new_mask(df, ("a", pl.col("b")), set_type()) == expected
        assert new_mask(df, pl.struct("a", "b"), set_type()) == expected
        assert (
            df.select(pl.struct("a", "b").hashfilter.update_bool(set_type()))
            .to_series()
            .to_list()
            == expected
        )

    def test_multi_column_keys_are_not_concatenated(self, set_type):
        df = pl.DataFrame({"a": ["ab", "a"], "b": ["c", "bc"]})
        assert new_mask(df, ["a", "b"], set_type()) == [True, True]

    def test_float_canonicalisation(self, set_type):
        nan = float("nan")
        df = pl.DataFrame({"f": [0.0, -0.0, nan, -nan, None, 1.0]})
        assert new_mask(df, "f", set_type()) == [True, False, True, False, True, True]
        df = df.with_columns(g=pl.lit(1))
        assert new_mask(df, ["f", "g"], set_type()) == [
            True,
            False,
            True,
            False,
            True,
            True,
        ]

    def test_nan_as_null_is_caller_normalised(self, set_type):
        df = pl.DataFrame({"f": [float("nan"), None]})
        assert new_mask(df, "f", set_type()) == [True, True]
        normalised = pl.col("f").fill_nan(None)
        assert new_mask(df, normalised, set_type()) == [True, False]


class TestNulls:
    def test_equal_is_default(self, set_type):
        df = pl.DataFrame({"k": ["a", None, None, "a"]})
        seen = set_type()
        assert new_mask(df, "k", seen) == [True, True, False, False]
        assert len(seen) == 2
        assert seen.contains(None)

    def test_null_differs_from_empty_string(self, set_type):
        df = pl.DataFrame({"k": ["", None, ""]})
        assert new_mask(df, "k", set_type()) == [True, True, False]

    def test_equal_multi_column(self, set_type):
        df = pl.DataFrame({"a": [1, 1, None, None], "b": [None, None, "x", "x"]})
        assert new_mask(df, ["a", "b"], set_type()) == [True, False, True, False]

    def test_ignore(self, set_type):
        df = pl.DataFrame({"a": [1, 1, None, None, 2], "b": ["x", None, "x", "x", "y"]})
        seen = set_type()
        assert new_mask(df, ["a", "b"], seen, nulls="ignore") == [
            True,
            None,
            None,
            None,
            True,
        ]
        assert len(seen) == 2
        seen = set_type()
        assert new_mask(df, "b", seen, nulls="ignore") == [
            True,
            None,
            False,
            False,
            True,
        ]
        assert not seen.contains(None)

    def test_ignore_lookups(self, set_type):
        seen = set_type()
        seen.insert(None)
        df = pl.DataFrame({"k": ["a", None]})
        assert df.select(
            is_in_hashset("k", seen, nulls="ignore")
        ).to_series().to_list() == [
            False,
            None,
        ]
        assert df.select(is_in_hashset("k", seen)).to_series().to_list() == [
            False,
            True,
        ]

    def test_ignore_struct_top_level_only(self, set_type):
        df = pl.DataFrame({"a": [None, None]}, schema={"a": pl.Int64})
        key = pl.struct("a")
        assert new_mask(df, key, set_type(), nulls="ignore") == [True, False]

    @pytest.mark.parametrize("values", [[], [None, None]])
    def test_inferred_null_dtype(self, set_type, values):
        seen = set_type()
        result = pl.LazyFrame({"k": values}).select(update_bool("k", seen)).collect()
        # Lazy queries may evaluate morsels in parallel, so only counts are stable.
        assert sorted(result.to_series().to_list()) == [False, True][2 - len(values) :]
        assert len(seen) == min(len(values), 1)

    def test_invalid_policy(self, set_type):
        with pytest.raises(ValueError, match="nulls must be"):
            update_bool("k", set_type(), nulls="drop")  # type: ignore[arg-type]


class TestLookups:
    def test_is_in_not_in_update(self, set_type):
        seen = set_type()
        pl.DataFrame({"a": [1, 2], "b": ["x", "y"]}).select(update(["a", "b"], seen))
        assert len(seen) == 2
        df = pl.DataFrame({"a": [1, 2, 1], "b": ["x", "x", None]})
        assert df.select(is_in_hashset(["a", "b"], seen)).to_series().to_list() == [
            True,
            False,
            False,
        ]
        assert df.select(not_in_hashset(["a", "b"], seen)).to_series().to_list() == [
            False,
            True,
            True,
        ]
        assert len(seen) == 2

    @pytest.mark.parametrize("function", [not_in_and_update, update_chain])
    def test_string_only_functions_are_rejected(self, set_type, function):
        with pytest.raises(TypeError, match="only supported for StringHashSet"):
            function("k", set_type())

    def test_string_hash_set_rejects_multi_column_and_equal_nulls(self):
        with pytest.raises(TypeError, match="single string column"):
            update_bool(["a", "b"], StringHashSet())
        with pytest.raises(ValueError, match="always ignores nulls"):
            update_bool("a", StringHashSet(), nulls="equal")
        df = pl.DataFrame({"a": ["x", None]})
        result = df.select(update_bool("a", StringHashSet(), nulls="ignore"))
        assert result.to_series().to_list() == [True, None]


class TestArena:
    def test_many_pages(self):
        seen = BinaryHashSet()
        keys = [f"{i:08d}" * 8 for i in range(200_000)]
        df = pl.DataFrame({"k": keys})
        assert all(new_mask(df, "k", seen))
        assert not any(new_mask(df, "k", seen))
        assert seen.memory_usage() > 200_000 * 64

    def test_huge_keys(self):
        seen = BinaryHashSet()
        big = b"x" * (3 << 20)
        assert seen.insert(big)
        assert seen.insert(big[:-1])
        assert seen.insert(b"x" * ((1 << 20) - 1))
        assert seen.insert(b"x" * ((1 << 20) - 2))
        assert not seen.insert(big)
        assert seen.contains(big[:-1])
        assert not seen.contains(big + b"x")
        assert len(seen) == 4


class TestLifetimeAndStreaming:
    def test_temporary_owner_survives_plan_clones_and_is_released(self, set_type):
        seen = set_type()
        reference = weakref.ref(seen)
        query = pl.LazyFrame({"a": [1, 1], "b": [2, 2]}).select(
            update_bool(["a", "b"], seen)
        )
        clone = query.clone()
        del query, seen
        gc.collect()
        assert reference() is not None
        assert clone.collect(engine="streaming").to_series().sum() == 1
        del clone
        gc.collect()
        assert reference() is None

    def test_expired_handle_is_a_compute_error(self, set_type):
        seen = set_type()
        prefix = "binary" if set_type is BinaryHashSet else "hash128"
        expression = register_plugin_function(
            plugin_path=PLUGIN_PATH,
            function_name=f"{prefix}_update_bool",
            args="id",
            kwargs={"set_id": seen._id(), "nulls": "equal"},
            is_elementwise=True,
            is_deterministic=False,
        )
        del seen
        gc.collect()
        with pytest.raises(pl.exceptions.ComputeError, match="handle expired"):
            pl.LazyFrame({"id": ["a"]}).select(expression).collect()

    def test_parquet_cross_batch_and_shared_sink(self, set_type, tmp_path):
        n = 60_000
        df = pl.DataFrame(
            {"a": [i % 25_000 for i in range(n)], "b": [i % 2 for i in range(n)]}
        )
        source = tmp_path / "source.parquet"
        destination = tmp_path / "sink.parquet"
        df.write_parquet(source, row_group_size=20_000)
        lf = pl.scan_parquet(source)
        seen = set_type.with_capacity(n)
        validation = lf.select(
            (~update_bool(["a", "b"], seen)).sum().alias("duplicates")
        )
        sink = lf.sink_parquet(destination, lazy=True)
        result, _ = pl.collect_all([validation, sink], engine="streaming")
        distinct = df.unique().height
        assert len(seen) == distinct
        assert result.item() == n - distinct
        assert pl.read_parquet(destination).height == n

    def test_validator_raises_at_first_duplicate(self, set_type, tmp_path):
        source = tmp_path / "source.parquet"
        values = list(range(50_000)) + [123]
        pl.DataFrame({"k": values, "v": [0.0] * len(values)}).write_parquet(
            source, row_group_size=10_000
        )
        seen = set_type()

        def validate(batch: pl.DataFrame) -> pl.DataFrame:
            if not batch.select(update_bool(["k", "v"], seen).all()).item():
                raise ValueError("duplicate key")
            return batch

        lf = pl.scan_parquet(source).map_batches(validate, streamable=True)
        with pytest.raises(ValueError, match="duplicate key"):
            lf.sink_parquet(tmp_path / "out.parquet", engine="streaming")

    def test_concurrent_updates(self, set_type):
        seen = set_type()
        chunks = [pl.DataFrame({"k": list(range(i, 200_000, 8))}) for i in range(8)]
        chunks.append(pl.DataFrame({"k": list(range(0, 200_000, 8))}))
        results: list[int] = []
        lock = threading.Lock()

        def run(df):
            new = df.select(update_bool("k", seen).sum()).item()
            with lock:
                results.append(new)

        threads = [threading.Thread(target=run, args=(df,)) for df in chunks]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(seen) == 200_000
        assert sum(results) == 200_000
