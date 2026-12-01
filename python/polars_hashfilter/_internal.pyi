"""Type stubs for the Rust extension module."""

from typing import List, Self

__version__: str

class StringHashSet:
    """A thread-safe wrapper around PlHashSet<String> for zero-copy sharing with Polars.

    The set is stored behind Arc<RwLock> allowing:
    - Multiple readers OR one writer at a time
    - Zero-copy when passed to Polars expressions
    - Thread-safe concurrent access from multiple LazyFrames
    """

    def __new__(cls) -> StringHashSet:
        """Create a new empty StringHashSet."""
        ...

    @staticmethod
    def with_capacity(capacity: int) -> StringHashSet:
        """Create a new StringHashSet with pre-allocated capacity."""
        ...

    @staticmethod
    def from_values(values: List[str]) -> StringHashSet:
        """Create a StringHashSet from a list of strings.

        This is one of the few places where data is copied from Python to Rust.
        """
        ...

    def insert(self, value: str) -> bool:
        """Insert a value into the set. Returns True if the value was newly inserted."""
        ...

    def contains(self, value: str) -> bool:
        """Check if a value exists in the set."""
        ...

    def remove(self, value: str) -> bool:
        """Remove a value from the set. Returns True if the value was present."""
        ...

    def __len__(self) -> int:
        """Get the number of elements in the set."""
        ...

    def is_empty(self) -> bool:
        """Check if the set is empty."""
        ...

    def clear(self) -> None:
        """Clear all elements from the set."""
        ...

    def to_list(self) -> List[str]:
        """Return all values as a Python list.

        This is one of the few places where data is copied from Rust to Python.
        """
        ...

    def __repr__(self) -> str:
        """String representation showing length."""
        ...

    def extend(self, values: List[str]) -> None:
        """Extend the set with values from a list.

        Copies values from Python to Rust.
        """
        ...

    def _ptr(self) -> int:
        """Get the memory address of the underlying set (for internal use)."""
        ...

    def _id(self) -> int:
        """Return the process-local checked expression handle."""
        ...

class _CompactKeySet:
    """Shared API of the memory-compact key sets.

    Keys are bytes: a single Binary/String column contributes its raw bytes;
    other dtypes and multi-column keys are row-encoded by Polars. `None` is the
    null key.
    """

    def __new__(cls) -> Self:
        """Create a new empty set."""
        ...

    @classmethod
    def with_capacity(cls, capacity: int) -> Self:
        """Create a new set with room for `capacity` keys without rehashing."""
        ...

    def insert(self, value: bytes | None) -> bool:
        """Insert a raw byte key. Returns True if the key was newly inserted."""
        ...

    def contains(self, value: bytes | None) -> bool:
        """Check whether a raw byte key is in the set."""
        ...

    def reserve(self, additional: int) -> None:
        """Reserve room for at least `additional` more keys."""
        ...

    def __len__(self) -> int:
        """Get the number of keys in the set."""
        ...

    def is_empty(self) -> bool:
        """Check if the set is empty."""
        ...

    def clear(self) -> None:
        """Remove all keys and release key storage."""
        ...

    def memory_usage(self) -> int:
        """Bytes allocated by the set's storage (excluding allocator overhead)."""
        ...

    def __repr__(self) -> str: ...
    def _ptr(self) -> int:
        """Get the memory address of the underlying set (for internal use)."""
        ...

    def _id(self) -> int:
        """Return the process-local checked expression handle."""
        ...

class BinaryHashSet(_CompactKeySet):
    """Exact, memory-compact set of byte keys stored in a paged arena."""

class Hash128Set(_CompactKeySet):
    """Set of 128-bit xxh3 hashes of byte keys (negligible false positives)."""
