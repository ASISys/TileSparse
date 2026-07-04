import logging
import os
import json
import tempfile
import time
import threading
from dataclasses import dataclass, asdict, field
from typing import Optional, List

logger = logging.getLogger(__name__)

# watchdog is an optional dependency. When installed, the config loader watches
# the JSON file with a filesystem observer (zero syscall overhead on the read
# path). When it is missing, the loader transparently falls back to mtime-based
# polling so the backend still works in environments without watchdog.
try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler

    _HAS_WATCHDOG = True
except ImportError:  # pragma: no cover - exercised only without watchdog
    Observer = None
    # Fall back to a plain base class so ConfigFileEventHandler still defines.
    FileSystemEventHandler = object
    _HAS_WATCHDOG = False


# ---------------------------------------------------------------------------
# Hardware ridge-point constants (TileSparse paper, Section 4.1, Eq. (1)/(3)).
#
# The attention operator becomes compute-bound once its arithmetic intensity
# a.i. = 2 * g_q / m_kv (Eq. 1) exceeds the GPU's ridge point tau_hw. To avoid
# wasting compute on a page that cannot saturate the hardware, Eq. (3) requires
# each page's active query-head count to be either 0 (fully pruned) or at least
#     tau_hw * m_kv / 2
# heads. For MLA (m_kv = 1) on A100 (tau_hw = 156) this floor is 78 heads,
# which is why the paper's Ambient-Tier head budgets are {80, 96, 112}.
# ---------------------------------------------------------------------------
RIDGE_POINT_TAU_HW = {
    "A100": 156,
    "H200": 206,
}
# KV multiplicity m_kv: 1 for MLA (K and V share one latent), 2 for MHA/GQA.
KV_MULTIPLICITY_MLA = 1


def min_active_head_count(tau_hw: int = RIDGE_POINT_TAU_HW["A100"],
                          m_kv: int = KV_MULTIPLICITY_MLA) -> int:
    """Minimum active query heads for a non-pruned page (Eq. (3), tau_hw*m_kv/2).

    A page must use either 0 heads or at least this many; anything in between
    stays memory-bound and buys no latency back over using the floor.
    """
    return -(-tau_hw * m_kv // 2)  # ceil(tau_hw * m_kv / 2)


# The data structure for the config, for type hints.
@dataclass
class SparseConfig:
    """
    Sparse attention configuration using absolute counts instead of ratios.

    The three counts below parameterize the tiered (2D) QK sparsity of the paper.
    The selected keys are split into two tiers:

      - Critical tier: the ``critical_top_count`` most important keys are computed
        against *all* Q heads.
      - Ambient tier: the remaining ``key_top_count - critical_top_count`` keys are
        computed against only ``ambient_head_count`` heads (per-page top heads).

    The resulting compute budget (number of query-key head-dot-products) is::

        compute_budget = critical_top_count * num_heads
                       + (key_top_count - critical_top_count) * ambient_head_count

    Two important special cases fall out of this parameterization:

      - K-only sparsity (ArkVale / Quest-style, no head pruning):
        set ``critical_top_count == key_top_count`` (every selected key uses all
        heads; the ambient tier is empty).
      - Single-tier QK sparsity (no critical tier):
        set ``critical_top_count == 0`` (every selected key uses only
        ``ambient_head_count`` heads).

    Args:
        key_top_count: Total number of key tokens to keep, across *both* the
                       critical and ambient tiers. None means no sparsification
                       (keep all). Converted to a page count internally based on
                       page_size.
        critical_top_count: Number of keys in the critical tier, i.e. the keys
                       computed against all Q heads. Must satisfy
                       0 <= critical_top_count <= key_top_count. None means no
                       sparsification. Converted to a page count internally based
                       on page_size.
                       NOTE: Special pages (the last and second-to-last pages) are
                       always treated as critical pages, so critical_top_count
                       includes these special pages.
        ambient_head_count: Number of Q heads used for the ambient tier (the keys
                       not in the critical tier). None means no sparsification
                       (use all heads).

        # Dynamic sparse configuration fields
        autotuner_enabled: Enable the AutoTuner (online per-layer tier/head search).
        token_budget: Token budget constraint for dynamic sparse. Used to compute key_top_count.
        ambient_head_count_options: List of ambient_head_count candidates for dynamic search.
        critical_top_count_options: List of critical_top_count candidates for dynamic search.
        update_interval: Number of iterations between dynamic config updates.
    """
    key_top_count: Optional[int] = None
    critical_top_count: Optional[int] = None
    ambient_head_count: Optional[int] = None

    # Dynamic sparse configuration
    autotuner_enabled: bool = False
    token_budget: Optional[int] = None
    ambient_head_count_options: List[int] = field(default_factory=list)
    critical_top_count_options: List[int] = field(default_factory=list)
    update_interval: int = 10000

    def __post_init__(self):
        self.validate()

    def validate(self):
        # Validate counts
        if self.key_top_count is not None:
            assert (
                self.key_top_count > 0
            ), f"key_top_count must be positive, got {self.key_top_count}"

        if self.critical_top_count is not None:
            assert (
                self.critical_top_count >= 0
            ), f"critical_top_count must be positive or zero, got {self.critical_top_count}"

            # critical_top_count should not exceed key_top_count if both are specified
            if self.key_top_count is not None:
                assert (
                    self.critical_top_count <= self.key_top_count
                ), f"critical_top_count ({self.critical_top_count}) must not exceed key_top_count ({self.key_top_count})"

        if self.ambient_head_count is not None:
            assert (
                self.ambient_head_count > 0
            ), f"ambient_head_count must be positive, got {self.ambient_head_count}"

        # Validate dynamic sparse configuration
        if self.autotuner_enabled:
            assert self.token_budget is not None and self.token_budget > 0, (
                f"token_budget must be positive when autotuner_enabled=True, "
                f"got {self.token_budget}"
            )
            assert (
                len(self.ambient_head_count_options) > 0
            ), "ambient_head_count_options must not be empty when autotuner_enabled=True"
            assert (
                len(self.critical_top_count_options) > 0
            ), "critical_top_count_options must not be empty when autotuner_enabled=True"
            assert all(
                h > 0 for h in self.ambient_head_count_options
            ), f"All ambient_head_count_options must be positive, got {self.ambient_head_count_options}"
            assert all(
                s >= 0 for s in self.critical_top_count_options
            ), f"All critical_top_count_options must be positive or zero, got {self.critical_top_count_options}"
            assert (
                self.update_interval > 0
            ), f"update_interval must be positive, got {self.update_interval}"


class ConfigFileEventHandler(FileSystemEventHandler):
    """
    Filesystem event handler that watches the config file for changes.

    Handles three event types:
    1. on_modified: the file content is written in place
    2. on_created: the file is created
    3. on_moved: the file is moved/renamed (os.replace triggers this)
    """

    def __init__(self, loader: "SparseConfigLoader"):
        super().__init__()
        self.loader = loader

    def on_modified(self, event):
        """Triggered when the file is modified (written in place)."""
        if not event.is_directory and os.path.abspath(
            event.src_path
        ) == os.path.abspath(self.loader.file_path):
            self.loader._reload_from_disk()

    def on_created(self, event):
        """Triggered when the file is created."""
        if not event.is_directory and os.path.abspath(
            event.src_path
        ) == os.path.abspath(self.loader.file_path):
            self.loader._reload_from_disk()

    def on_moved(self, event):
        """
        Triggered when the file is moved/renamed.

        Important: os.replace()'s atomic swap triggers this event, and that is
        exactly how SparseConfigUpdater applies an update.
        """
        if not event.is_directory and os.path.abspath(
            event.dest_path
        ) == os.path.abspath(self.loader.file_path):
            self.loader._reload_from_disk()


class SparseConfigLoader:
    """
    Config loader. When watchdog is available it watches the file and reloads
    automatically on change with zero per-read syscall overhead; otherwise it
    falls back to mtime-based polling.
    """

    def __init__(
        self,
        file_path: str,
        default_config: Optional[SparseConfig] = None,
    ):
        self.file_path = os.path.abspath(file_path)
        self._lock = threading.RLock()  # reentrant lock for thread safety
        self._cached_config = default_config if default_config else SparseConfig()
        self._observer = None
        self._config_version = 0  # Version tracking for dynamic sparse updates
        self._last_mtime = None  # For the polling fallback

        # Ensure the config directory exists so writers/readers agree on the path.
        dir_path = os.path.dirname(self.file_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)

        # Load once at startup.
        self._reload_from_disk()

        # Prefer watchdog (event-driven, no per-read syscall); otherwise poll.
        if _HAS_WATCHDOG:
            self._start_watching()
            logger.info("Sparse config: watchdog mode for %s", self.file_path)
        else:
            logger.info(
                "Sparse config: watchdog not installed; using mtime-polling "
                "mode for %s",
                self.file_path,
            )

    def _start_watching(self):
        """Start the watchdog observer on the config file's directory."""
        event_handler = ConfigFileEventHandler(self)
        self._observer = Observer()

        dir_path = os.path.dirname(self.file_path)
        watch_dir = dir_path if dir_path else "."
        self._observer.schedule(event_handler, watch_dir, recursive=False)
        self._observer.start()

    def _reload_from_disk(self):
        """
        Read the file and parse the JSON. On failure (missing file or invalid
        JSON) log the error but do not crash, keeping the previous config.
        """
        with self._lock:
            try:
                with open(self.file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # Update cache
                new_config = SparseConfig(**data)
                self._cached_config = new_config
                self._config_version += 1  # Increment version on successful reload
                try:
                    self._last_mtime = os.path.getmtime(self.file_path)
                except OSError:
                    self._last_mtime = None

                logger.debug(
                    "Sparse config reloaded from %s: %s",
                    self.file_path,
                    self._cached_config,
                )

            except FileNotFoundError:
                # The file may not exist yet, or was deleted; ignore.
                logger.warning(
                    "Sparse config %s not found, keeping old config.",
                    self.file_path,
                )
            except json.JSONDecodeError:
                # The file may be corrupt; keep the old config.
                logger.error(
                    "Invalid JSON in sparse config %s, keeping old config.",
                    self.file_path,
                )
            except Exception as e:
                logger.error("Unexpected error reading sparse config: %s", e)

    def _poll_for_changes(self):
        """Reload the config if the file's mtime changed (polling fallback)."""
        try:
            mtime = os.path.getmtime(self.file_path)
        except OSError:
            return
        if mtime != self._last_mtime:
            self._reload_from_disk()

    def get_config(self) -> SparseConfig:
        """
        Return the current config.

        In watchdog mode the cached config is returned directly (zero syscall
        overhead; updates arrive via filesystem events). In the polling fallback
        the file's mtime is checked and the config reloaded on change.
        """
        with self._lock:
            if not _HAS_WATCHDOG:
                self._poll_for_changes()
            return self._cached_config

    def get_version(self) -> int:
        """
        Return the current config version.

        The version is incremented on every successful reload and is used by the
        dynamic sparse config manager to detect config changes.
        """
        with self._lock:
            return self._config_version

    def stop(self):
        """Stop watching the file and release resources."""
        if self._observer is not None:
            self._observer.stop()
            self._observer.join()
            self._observer = None
            logger.info("Sparse config: stopped watching %s", self.file_path)

    def __del__(self):
        """Destructor: release the observer."""
        self.stop()


# Process-wide registry of loaders keyed by absolute config path. Modules that
# read the sparse config should go through get_shared_config_loader() so that
# (a) the loader (and its watcher thread) is created lazily on first use rather
# than as a module-import side effect, and (b) all consumers of the same config
# file share a single loader instead of each starting its own watcher.
_shared_loaders: dict = {}
_shared_loaders_lock = threading.Lock()


def get_shared_config_loader(file_path: Optional[str] = None) -> "SparseConfigLoader":
    """Return the shared SparseConfigLoader for ``file_path``, creating it once.

    If ``file_path`` is None it defaults to the SPARSE_CONFIG_PATH environment
    variable (or ``.local/sparse_config.json``).
    """
    if file_path is None:
        file_path = os.getenv("SPARSE_CONFIG_PATH", ".local/sparse_config.json")
    key = os.path.abspath(file_path)
    with _shared_loaders_lock:
        loader = _shared_loaders.get(key)
        if loader is None:
            loader = SparseConfigLoader(file_path)
            _shared_loaders[key] = loader
        return loader


class SparseConfigUpdater:
    # Seconds to wait after an atomic config write so the reader process's
    # watchdog observer can pick up the new file before we return. This is a
    # coarse cross-process handshake; a future refactor should replace it with
    # an explicit acknowledgement (see the open-source plan §7).
    _PROPAGATION_DELAY_S = 2.0

    def __init__(self, file_path: str):
        self.file_path = file_path

    def update(
        self,
        key_top_count: Optional[int] = None,
        critical_top_count: Optional[int] = None,
        ambient_head_count: Optional[int] = None,
        autotuner_enabled: bool = False,
        token_budget: Optional[int] = None,
        ambient_head_count_options: Optional[List[int]] = None,
        critical_top_count_options: Optional[List[int]] = None,
        update_interval: int = 10000,
        **kwargs,
    ):
        """
        Update the config. Uses an atomic write so the ConfigLoader always sees
        a consistent file.

        Args:
            key_top_count: Number of key tokens to keep. None means no sparsification.
            critical_top_count: Number of critical tokens. None means no sparsification.
            ambient_head_count: Number of Q heads to use. None means no sparsification.
            autotuner_enabled: Enable the AutoTuner (online per-layer tier/head search).
            token_budget: Token budget constraint for dynamic sparse.
            ambient_head_count_options: List of ambient_head_count candidates for dynamic search.
            critical_top_count_options: List of critical_top_count candidates for dynamic search.
            update_interval: Number of iterations between dynamic config updates.
        """
        # Convert None to empty list for options
        if ambient_head_count_options is None:
            ambient_head_count_options = []
        if critical_top_count_options is None:
            critical_top_count_options = []

        config = SparseConfig(
            key_top_count=key_top_count,
            critical_top_count=critical_top_count,
            ambient_head_count=ambient_head_count,
            autotuner_enabled=autotuner_enabled,
            token_budget=token_budget,
            ambient_head_count_options=ambient_head_count_options,
            critical_top_count_options=critical_top_count_options,
            update_interval=update_interval,
        )
        data = asdict(config)

        # 1. Determine the directory (the temp file and target must live on the
        #    same filesystem/partition, otherwise os.replace is not atomic).
        dir_name = os.path.dirname(os.path.abspath(self.file_path))
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)

        # 2. Write a temporary file. delete=False is required because we rename
        #    it ourselves.
        with tempfile.NamedTemporaryFile('w', dir=dir_name, delete=False, encoding='utf-8') as tf:
            json.dump(data, tf, indent=4)
            temp_name = tf.name
            # Flush buffers to disk to make sure the data is written.
            tf.flush()
            os.fsync(tf.fileno())

        # 3. Atomic replace: this is instantaneous, so the loader sees either the
        #    old file or the new file, never a partial write.
        try:
            os.replace(temp_name, self.file_path)
            time.sleep(self._PROPAGATION_DELAY_S)
        except OSError as e:
            logger.error("Error updating sparse config file: %s", e)
            # If the rename failed, clean up the temp file.
            if os.path.exists(temp_name):
                os.remove(temp_name)
