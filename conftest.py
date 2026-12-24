# The pytest-xdist workers share the JAX compilation cache. JAX writes an entry in
# place and without a lock, so two workers writing the same one can corrupt it for
# good, and a third can read it half written. Both can crash the worker that loads it.
# Writing to a temporary file and renaming it is atomic.
import os

from jax._src.lru_cache import _CACHE_SUFFIX, LRUCache

_put = LRUCache.put


def _atomic_put(self: LRUCache, key: str, value: bytes):
    # with a maximum size, JAX holds a file lock and keeps the eviction bookkeeping
    if self.eviction_enabled:
        _put(self, key, value)
        return

    path = self.path / f'{key}{_CACHE_SUFFIX}'
    if not path.exists():
        temporary_path = self.path / f'{key}.{os.getpid()}.tmp'
        temporary_path.write_bytes(value)
        temporary_path.replace(path)


LRUCache.put = _atomic_put
