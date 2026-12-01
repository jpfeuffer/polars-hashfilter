//! Memory-compact key sets for streaming uniqueness checks.
//!
//! - `BinaryHashSet`: exact set of byte keys stored in a paged arena.
//! - `Hash128Set`: set of 128-bit xxh3 hashes of the byte keys (probabilistic).
//!
//! Both are shared with Polars expressions through checked weak-handle registries,
//! like `StringHashSet`.

use crate::keys::Key;
use hashbrown::hash_table::Entry;
use hashbrown::{HashSet, HashTable};
use polars::prelude::{PolarsError, PolarsResult};
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use xxhash_rust::xxh3::{xxh3_128, xxh3_64};

/// Operations shared by the expression kernels.
pub(crate) trait KeySet: Send + Sync + 'static {
    /// Insert a key. Returns true if it was newly inserted.
    fn insert_key(&mut self, key: Key<'_>) -> bool;
    fn contains_key(&self, key: Key<'_>) -> bool;
    fn reserve(&mut self, additional: usize);
}

/// Process-local registry mapping handle ids to weakly held sets.
pub(crate) struct Registry<T> {
    name: &'static str,
    next_id: AtomicU64,
    sets: OnceLock<Mutex<BTreeMap<u64, Weak<RwLock<T>>>>>,
}

impl<T> Registry<T> {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            next_id: AtomicU64::new(1),
            sets: OnceLock::new(),
        }
    }

    fn map(&self) -> &Mutex<BTreeMap<u64, Weak<RwLock<T>>>> {
        self.sets.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    fn register(&self, set: &Arc<RwLock<T>>) -> u64 {
        let id = self
            .next_id
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .unwrap_or_else(|_| panic!("{} handle space exhausted", self.name));
        self.map()
            .lock()
            .unwrap_or_else(|_| panic!("{} registry poisoned", self.name))
            .insert(id, Arc::downgrade(set));
        id
    }

    fn unregister(&self, id: u64) {
        if let Ok(mut map) = self.map().lock() {
            map.remove(&id);
        }
    }

    pub(crate) fn lookup(&self, id: u64) -> PolarsResult<Arc<RwLock<T>>> {
        let sets = self
            .map()
            .lock()
            .map_err(|e| PolarsError::ComputeError(e.to_string().into()))?;
        sets.get(&id).and_then(Weak::upgrade).ok_or_else(|| {
            PolarsError::ComputeError(
                format!("{} handle expired or belongs to another process", self.name).into(),
            )
        })
    }
}

pub(crate) static BINARY_SETS: Registry<ByteKeySet> = Registry::new("BinaryHashSet");
pub(crate) static HASH128_SETS: Registry<Hash128KeySet> = Registry::new("Hash128Set");

// ---------------------------------------------------------------------------
// Exact byte-key set
// ---------------------------------------------------------------------------

const PAGE_BITS: u32 = 20;
/// Maximum arena page size (1 MiB). Keys never span pages.
const PAGE_SIZE: usize = 1 << PAGE_BITS;
const FIRST_PAGE_SIZE: usize = 4096;
/// Slots pack `(arena offset << LEN_BITS) | len`.
const LEN_BITS: u32 = 20;
const LEN_MASK: u64 = (1 << LEN_BITS) - 1;
/// `len` value marking a key stored out of line in `overflow` (offset = index).
const OVERFLOW_LEN: u64 = LEN_MASK;

/// Exact set of byte strings.
///
/// Key bytes are appended to a paged arena (pages grow geometrically up to 1 MiB, so
/// growth never copies existing keys). The hash table only stores one packed `u64`
/// per key (arena offset + length) plus hashbrown's one control byte; hashes are
/// recomputed from the arena when the table grows. Keys of 1 MiB or more are stored
/// out of line.
pub(crate) struct ByteKeySet {
    pages: Vec<Vec<u8>>,
    overflow: Vec<Box<[u8]>>,
    table: HashTable<u64>,
    has_null: bool,
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    xxh3_64(bytes)
}

#[inline]
fn slot_bytes<'a>(pages: &'a [Vec<u8>], overflow: &'a [Box<[u8]>], slot: u64) -> &'a [u8] {
    let len = slot & LEN_MASK;
    let offset = slot >> LEN_BITS;
    if len == OVERFLOW_LEN {
        &overflow[offset as usize]
    } else {
        let page = (offset >> PAGE_BITS) as usize;
        let start = (offset & (PAGE_SIZE as u64 - 1)) as usize;
        &pages[page][start..start + len as usize]
    }
}

impl ByteKeySet {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            pages: Vec::new(),
            overflow: Vec::new(),
            table: HashTable::with_capacity(capacity),
            has_null: false,
        }
    }

    /// Copy `bytes` into the arena and return its packed slot.
    fn store(pages: &mut Vec<Vec<u8>>, overflow: &mut Vec<Box<[u8]>>, bytes: &[u8]) -> u64 {
        let len = bytes.len();
        if len as u64 >= OVERFLOW_LEN {
            overflow.push(bytes.into());
            return (((overflow.len() - 1) as u64) << LEN_BITS) | OVERFLOW_LEN;
        }
        let needs_page = pages
            .last()
            .is_none_or(|page| page.capacity() - page.len() < len);
        if needs_page {
            let next = pages
                .last()
                .map_or(FIRST_PAGE_SIZE, |page| page.capacity().saturating_mul(2));
            let capacity = next.max(len).clamp(FIRST_PAGE_SIZE, PAGE_SIZE);
            pages.push(Vec::with_capacity(capacity));
        }
        let page_index = pages.len() - 1;
        let page = &mut pages[page_index];
        let start = page.len();
        page.extend_from_slice(bytes);
        let offset = ((page_index as u64) << PAGE_BITS) | start as u64;
        (offset << LEN_BITS) | len as u64
    }

    /// Allocated bytes (arena pages + out-of-line keys + hash table).
    fn memory_usage(&self) -> usize {
        let pages: usize = self.pages.iter().map(Vec::capacity).sum();
        let overflow: usize = self.overflow.iter().map(|b| b.len()).sum();
        pages
            + self.pages.capacity() * std::mem::size_of::<Vec<u8>>()
            + overflow
            + self.overflow.capacity() * std::mem::size_of::<Box<[u8]>>()
            + self.table.allocation_size()
    }

    fn len(&self) -> usize {
        self.table.len() + usize::from(self.has_null)
    }

    fn clear(&mut self) {
        self.pages = Vec::new();
        self.overflow = Vec::new();
        self.table.clear();
        self.has_null = false;
    }
}

impl KeySet for ByteKeySet {
    fn insert_key(&mut self, key: Key<'_>) -> bool {
        let bytes = match key {
            Key::Null => return !std::mem::replace(&mut self.has_null, true),
            Key::Bytes(bytes) => bytes,
        };
        let Self {
            pages,
            overflow,
            table,
            ..
        } = self;
        let hash = hash_bytes(bytes);
        let entry = table.entry(
            hash,
            |&slot| slot_bytes(pages, overflow, slot) == bytes,
            |&slot| hash_bytes(slot_bytes(pages, overflow, slot)),
        );
        match entry {
            Entry::Occupied(_) => false,
            Entry::Vacant(vacant) => {
                vacant.insert(Self::store(pages, overflow, bytes));
                true
            }
        }
    }

    fn contains_key(&self, key: Key<'_>) -> bool {
        match key {
            Key::Null => self.has_null,
            Key::Bytes(bytes) => self
                .table
                .find(hash_bytes(bytes), |&slot| {
                    slot_bytes(&self.pages, &self.overflow, slot) == bytes
                })
                .is_some(),
        }
    }

    fn reserve(&mut self, additional: usize) {
        let Self {
            pages,
            overflow,
            table,
            ..
        } = self;
        table.reserve(additional, |&slot| {
            hash_bytes(slot_bytes(pages, overflow, slot))
        });
    }
}

// ---------------------------------------------------------------------------
// 128-bit hash set
// ---------------------------------------------------------------------------

/// Pass-through hasher for values that already are uniformly distributed hashes.
#[derive(Default)]
pub(crate) struct FoldHasher(u64);

impl Hasher for FoldHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        // Only used if something other than a u128 is hashed.
        self.0 = xxh3_64(bytes) ^ self.0.rotate_left(5);
    }

    fn write_u128(&mut self, value: u128) {
        self.0 = (value as u64) ^ ((value >> 64) as u64);
    }
}

/// Set of xxh3-128 hashes of byte keys.
pub(crate) struct Hash128KeySet {
    table: HashSet<u128, BuildHasherDefault<FoldHasher>>,
    has_null: bool,
}

impl Hash128KeySet {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            table: HashSet::with_capacity_and_hasher(capacity, Default::default()),
            has_null: false,
        }
    }

    fn memory_usage(&self) -> usize {
        self.table.allocation_size()
    }

    fn len(&self) -> usize {
        self.table.len() + usize::from(self.has_null)
    }

    fn clear(&mut self) {
        self.table.clear();
        self.has_null = false;
    }
}

impl KeySet for Hash128KeySet {
    fn insert_key(&mut self, key: Key<'_>) -> bool {
        match key {
            Key::Null => !std::mem::replace(&mut self.has_null, true),
            Key::Bytes(bytes) => self.table.insert(xxh3_128(bytes)),
        }
    }

    fn contains_key(&self, key: Key<'_>) -> bool {
        match key {
            Key::Null => self.has_null,
            Key::Bytes(bytes) => self.table.contains(&xxh3_128(bytes)),
        }
    }

    fn reserve(&mut self, additional: usize) {
        self.table.reserve(additional);
    }
}

// ---------------------------------------------------------------------------
// Python classes
// ---------------------------------------------------------------------------

fn lock_err(e: impl std::fmt::Display) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string())
}

fn to_key(value: Option<&[u8]>) -> Key<'_> {
    value.map_or(Key::Null, Key::Bytes)
}

macro_rules! key_set_pyclass {
    ($py_name:ident, $inner:ty, $registry:ident, $doc:literal) => {
        #[doc = $doc]
        #[pyclass(skip_from_py_object, weakref)]
        pub struct $py_name {
            pub(crate) inner: Arc<RwLock<$inner>>,
            id: u64,
        }

        impl $py_name {
            fn from_set(set: $inner) -> Self {
                let inner = Arc::new(RwLock::new(set));
                let id = $registry.register(&inner);
                Self { inner, id }
            }
        }

        impl Drop for $py_name {
            fn drop(&mut self) {
                $registry.unregister(self.id);
            }
        }

        impl Default for $py_name {
            fn default() -> Self {
                Self::new()
            }
        }

        #[pymethods]
        impl $py_name {
            /// Create a new empty set.
            #[new]
            pub fn new() -> Self {
                Self::from_set(<$inner>::with_capacity(0))
            }

            /// Create a new set with room for `capacity` keys without rehashing.
            #[staticmethod]
            pub fn with_capacity(capacity: usize) -> Self {
                Self::from_set(<$inner>::with_capacity(capacity))
            }

            /// Insert a raw byte key (`None` is the null key). Returns true if new.
            #[pyo3(signature = (value))]
            pub fn insert(&self, value: Option<&[u8]>) -> PyResult<bool> {
                let mut guard = self.inner.write().map_err(lock_err)?;
                Ok(guard.insert_key(to_key(value)))
            }

            /// Check whether a raw byte key (`None` is the null key) is in the set.
            #[pyo3(signature = (value))]
            pub fn contains(&self, value: Option<&[u8]>) -> PyResult<bool> {
                let guard = self.inner.read().map_err(lock_err)?;
                Ok(guard.contains_key(to_key(value)))
            }

            /// Reserve room for at least `additional` more keys.
            pub fn reserve(&self, additional: usize) -> PyResult<()> {
                let mut guard = self.inner.write().map_err(lock_err)?;
                guard.reserve(additional);
                Ok(())
            }

            /// Get the number of keys in the set.
            pub fn __len__(&self) -> PyResult<usize> {
                let guard = self.inner.read().map_err(lock_err)?;
                Ok(guard.len())
            }

            /// Check if the set is empty.
            pub fn is_empty(&self) -> PyResult<bool> {
                Ok(self.__len__()? == 0)
            }

            /// Remove all keys and release key storage.
            pub fn clear(&self) -> PyResult<()> {
                let mut guard = self.inner.write().map_err(lock_err)?;
                guard.clear();
                Ok(())
            }

            /// Bytes allocated by the set's storage (excluding allocator overhead).
            pub fn memory_usage(&self) -> PyResult<usize> {
                let guard = self.inner.read().map_err(lock_err)?;
                Ok(guard.memory_usage())
            }

            pub fn __repr__(&self) -> PyResult<String> {
                Ok(format!("{}(len={})", stringify!($py_name), self.__len__()?))
            }

            /// Get the memory address of the underlying set (diagnostic only).
            pub fn _ptr(&self) -> usize {
                Arc::as_ptr(&self.inner) as usize
            }

            pub fn _id(&self) -> u64 {
                self.id
            }
        }
    };
}

key_set_pyclass!(
    BinaryHashSet,
    ByteKeySet,
    BINARY_SETS,
    "Exact, memory-compact set of byte keys (raw Binary/String or row-encoded columns)."
);
key_set_pyclass!(
    Hash128Set,
    Hash128KeySet,
    HASH128_SETS,
    "Set of 128-bit xxh3 hashes of byte keys (~16 B/key, negligible false positives)."
);
