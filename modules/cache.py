import os
import threading

from modules.metadata_cache import MetadataCache
from modules.paths import data_path

cache_lock = threading.Lock()
cache_dir = os.environ.get("SD_WEBUI_CACHE_DIR", os.path.join(data_path, "cache"))
caches = {}


def dump_cache():
    """Compatibility no-op: writes are committed immediately."""


def cache(subsection):
    """
    Retrieves or initializes a cache for a specific subsection.

    Parameters:
        subsection (str): The subsection identifier for the cache.

    Returns:
        MetadataCache: The cache data for the specified subsection.
    """

    cache_obj = caches.get(subsection)
    if cache_obj is None:
        with cache_lock:
            cache_obj = caches.get(subsection)
            if cache_obj is None:
                cache_obj = MetadataCache(os.path.join(cache_dir, subsection))
                caches[subsection] = cache_obj

    return cache_obj


def cached_data_for_file(subsection, title, filename, func, prefetched_entry=..., pending_writes=None):
    """
    Retrieves or generates data for a specific file, using a caching mechanism.

    Parameters:
        subsection (str): The subsection of the cache to use.
        title (str): The title of the data entry in the subsection of the cache.
        filename (str): The path to the file to be checked for modifications.
        func (callable): A function that generates the data if it is not available in the cache.
        prefetched_entry: Omit to query the cache, or pass None for a known miss.
        pending_writes: Optional mapping for the caller to save generated entries in a batch.

    Returns:
        dict or None: The cached or generated data, or None if data generation fails.

    The function implements a caching mechanism for data stored in files.
    It checks if the data associated with the given `title` is present in the cache and compares the
    modification time of the file with the cached modification time. If the file has been modified,
    the cache is considered invalid and the data is regenerated using the provided `func`.
    Otherwise, the cached data is returned.

    If the data generation fails, None is returned to indicate the failure. Otherwise, the generated
    or cached data is returned as a dictionary.
    """

    from modules.file_identity import cache_file_identity

    existing_cache = cache(subsection)
    file_identity = cache_file_identity(filename)
    if file_identity[-1] is None:
        return func()

    entry = existing_cache.get(title) if prefetched_entry is ... else prefetched_entry
    # A replacement can have an older timestamp or reuse another file's title.
    # Legacy entries without an identity are refreshed once.
    if entry and entry.get("file_identity") != file_identity:
        entry = None

    if not entry or "value" not in entry:
        value = func()
        if value is None:
            return None

        entry = {"mtime": file_identity[1] / 1_000_000_000, "file_identity": file_identity, "value": value}
        if pending_writes is None:
            existing_cache[title] = entry
            dump_cache()
        else:
            pending_writes[title] = entry

    return entry["value"]
