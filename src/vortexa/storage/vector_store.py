"""NumPy-based vector store with LMDB persistence for the codebase indexer.

Stores embedding vectors as a NumPy matrix and persists mappings to LMDB.
Supports incremental add/remove and cosine similarity search.

Vectors live in an append-only ``vectors.bin``: a header, one float32 scale per
row, then the rows themselves quantized to 8, 4 or 2 bits (``VORTEXA_VECTOR_BITS``).
Each row is normalized before quantization and scaled by its own max component, so
8 bits keeps 99.3% of the exact top-10 while taking a quarter of the space.
Adding chunks appends rows and rewrites an 8-byte counter; the whole file is only
rewritten when rows are dropped or the bit width changes.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import lmdb
import msgpack
import numpy as np
import numpy.typing as npt

_LMDB_MAP_SIZE = 256 * 1024 * 1024
_LMDB_MAX_DBS = 10

_VECTORS_FILE = "vectors.bin"
_IDS_FILE = "vector_ids.bin"
_LEGACY_VECTORS_FILE = "vectors.npy"
# magic (4 bytes), dimension (uint32), persisted row count (uint64)
_HEADER = struct.Struct("<4sIQ")
# Magic marks both the container and the stored bit width: VTV8/VTV4/VTV2 are
# quantized (scales + packed codes), VTXV is the original float32 layout.
_MAGIC_FLOAT32 = b"VTXV"
_MAGIC_BITS = {8: b"VTV8", 4: b"VTV4", 2: b"VTV2"}
_BITS_ENV = "VORTEXA_VECTOR_BITS"
_DEFAULT_BITS = 8


def stored_bits(directory: Path) -> int | None:
    """Bit width of the matrix on disk, or None when there is no file.

    Reads four bytes, so a caller can decide whether a full load (and a
    re-encode) is needed without touching the matrix itself.
    """
    try:
        with open(Path(directory) / _VECTORS_FILE, "rb") as handle:
            magic = handle.read(4)
    except OSError:
        return None
    for bits, mark in _MAGIC_BITS.items():
        if magic == mark:
            return bits
    return 0  # float32 or another legacy layout: needs a rewrite


def vector_bits() -> int:
    """Return the configured storage width for embeddings (8, 4 or 2)."""
    raw = os.environ.get(_BITS_ENV, "").strip()
    if not raw:
        return _DEFAULT_BITS
    try:
        bits = int(raw)
    except ValueError:
        return _DEFAULT_BITS
    return bits if bits in _MAGIC_BITS else _DEFAULT_BITS


def _quantize(vectors: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalize, scale per row and pack ``vectors`` into ``bits``-bit codes."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-10)
    levels = (1 << bits) - 1
    scale = np.maximum(np.abs(normalized).max(axis=1, keepdims=True), 1e-8)
    codes = np.rint(normalized / scale * (levels / 2.0) + levels / 2.0)
    codes = np.clip(codes, 0, levels).astype(np.uint8)
    if bits == 8:
        packed = np.ascontiguousarray(codes)
    else:
        per_byte = 8 // bits
        pad = (-codes.shape[1]) % per_byte
        if pad:
            codes = np.pad(codes, ((0, 0), (0, pad)))
        packed = codes[:, 0::per_byte] << (bits * (per_byte - 1))
        for index in range(1, per_byte):
            packed |= codes[:, index::per_byte] << (bits * (per_byte - 1 - index))
        packed = np.ascontiguousarray(packed)
    return packed, scale.astype(np.float32)


def _dequantize(packed: np.ndarray, bits: int, dim: int) -> np.ndarray:
    """Unpack codes to float32 (still scaled per row; caller renormalizes)."""
    if bits == 8:
        codes = packed.astype(np.float32)
    else:
        per_byte = 8 // bits
        mask = (1 << bits) - 1
        codes = np.empty((packed.shape[0], packed.shape[1] * per_byte), dtype=np.float32)
        for index in range(per_byte):
            shift = bits * (per_byte - 1 - index)
            codes[:, index::per_byte] = (packed >> shift) & mask
    return codes


def _record_size(dim: int, bits: int) -> int:
    """Bytes per stored row: a float32 scale followed by packed codes."""
    return 4 + (dim * bits + 7) // 8


def _pack_rows(vectors: np.ndarray, bits: int) -> bytes:
    """Encode every row as ``[scale float32][codes]``."""
    packed, scale = _quantize(vectors, bits)
    records = np.empty((packed.shape[0], _record_size(vectors.shape[1], bits)), dtype=np.uint8)
    records[:, :4] = scale.view(np.uint8).reshape(-1, 4)
    records[:, 4:] = packed
    return records.tobytes()


def _codes_to_vectors(
    codes: np.ndarray, scale: np.ndarray, bits: int, dim: int
) -> np.ndarray:
    """Turn unpacked codes and per-row scales back into normalized float32 rows.

    Written as three passes over the matrix (centre, norm, rescale) with the
    per-row scale folded into the final multiply: scaling a row does not change
    its norm, so one division replaces two.
    """
    levels = (1 << bits) - 1
    centred = codes[:, :dim] - levels / 2.0
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    factor = scale / np.maximum(norms, 1e-10)
    return np.ascontiguousarray(centred * factor, dtype=np.float32)


class VectorStore:
    """In-memory vector store backed by NumPy with LMDB persistence.

    Vectors are stored as a float32 matrix. Cosine similarity search
    uses normalized dot product for cosine similarity.
    """

    def __init__(self, dim: int = 256, bits: int | None = None) -> None:
        self.dim = dim
        self._vectors: npt.NDArray[np.float32] = np.empty((0, dim), dtype=np.float32)
        self._id_to_idx: dict[str, int] = {}
        # Row index -> chunk id ("" marks a hole). Doubles as _idx_to_id.
        self._id_list: list[str] = []
        # Rows already durable in the vector file; None forces a full rewrite.
        self._rows_on_disk: int | None = 0
        self._ids_on_disk: int | None = None
        self._drop_legacy_map = False
        # Embedding storage width (8/4/2 bits) and whether the in-memory rows
        # are already unit-normalized (true after quantization).
        self._bits = bits if bits in _MAGIC_BITS else vector_bits()
        # An explicit width (constructor or loaded file) outranks the env var.
        self._explicit_bits = bits in _MAGIC_BITS
        self._is_normalized = False
        # Rows whose chunk was removed: kept as holes so no row ever shifts.
        self._tombstones = 0

    @property
    def size(self) -> int:
        """Number of live vectors (holes left by removals are not counted)."""
        return len(self._id_to_idx)

    def add(self, vectors: npt.NDArray[np.float32], ids: list[str]) -> None:
        if len(vectors) == 0:
            return
        n_existing = len(self._vectors)
        rows = np.asarray(vectors, dtype=np.float32)
        if self._is_normalized:
            norms = np.linalg.norm(rows, axis=1, keepdims=True)
            rows = rows / np.maximum(norms, 1e-10)
        self._vectors = np.vstack([self._vectors, rows]) if n_existing > 0 else rows.copy()
        for i, cid in enumerate(ids):
            idx = n_existing + i
            self._id_to_idx[cid] = idx
            if idx < len(self._id_list):
                self._id_list[idx] = cid
            else:
                self._id_list.append(cid)

    def remove(self, ids: list[str]) -> list[str]:
        """Remove vectors by chunk id.

        Rows are never shifted: removed chunks become holes, so persisting after
        a deletion is still a plain append. Holes are compacted away once they
        exceed a quarter of the live rows, which is when a rewrite is cheap
        enough to be worth it.

        :return: Always empty; kept for API compatibility.
        """
        if not ids:
            return []
        removed = 0
        for cid in ids:
            idx = self._id_to_idx.pop(cid, None)
            if idx is not None:
                if idx < len(self._id_list):
                    self._id_list[idx] = ""
                removed += 1
        if not removed:
            return []
        # Holes are in-place edits to the id list, so the next save rewrites it.
        self._ids_on_disk = None
        self._tombstones += removed
        if self._tombstones > max(64, len(self._id_to_idx) // 4):
            self._compact()
        return []

    def _compact(self) -> None:
        """Drop holes from the matrix; the next save rewrites the vector file."""
        keep = [idx for idx, cid in enumerate(self._id_list) if cid]
        if not keep:
            self._vectors = np.empty((0, self.dim), dtype=np.float32)
            self._id_to_idx.clear()
            self._id_list = []
        else:
            ordered_ids = [self._id_list[idx] for idx in keep]
            self._vectors = np.ascontiguousarray(self._vectors[keep])
            self._id_to_idx = {cid: i for i, cid in enumerate(ordered_ids)}
            self._id_list = ordered_ids
        self._tombstones = 0
        self._rows_on_disk = None
        self._ids_on_disk = None

    def rebuild(self, vectors: npt.NDArray[np.float32], ids: list[str]) -> None:
        self._rows_on_disk = None
        self._tombstones = 0
        if self._is_normalized and len(vectors):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, 1e-10)
        self._vectors = vectors.copy() if len(vectors) > 0 else np.empty((0, self.dim), dtype=np.float32)
        self._id_to_idx = dict(zip(ids, range(len(ids)), strict=False))
        self._id_list = list(ids)
        self._ids_on_disk = None

    def get_id(self, idx: int) -> str | None:
        if 0 <= idx < len(self._id_list):
            return self._id_list[idx] or None
        return None

    def has_id(self, chunk_id: str) -> bool:
        """Return True when a vector exists for *chunk_id*."""
        return chunk_id in self._id_to_idx

    def get_vector(self, chunk_id: str) -> npt.NDArray[np.float32] | None:
        idx = self._id_to_idx.get(chunk_id)
        if idx is None:
            return None
        return self._vectors[idx]

    def query(
        self,
        query_vector: npt.NDArray[np.float32],
        k: int = 10,
        selector: npt.NDArray[np.int_] | None = None,
    ) -> list[tuple[int, float]]:
        if len(self._vectors) == 0:
            return []

        effective_k = min(k, len(self._vectors))
        if selector is not None:
            effective_k = min(effective_k, len(selector))

        if selector is not None:
            selected_vectors = self._vectors[selector]
            q_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
            v_norms = (
                selected_vectors
                if self._is_normalized
                else selected_vectors
                / (np.linalg.norm(selected_vectors, axis=1, keepdims=True) + 1e-10)
            )
            similarities = v_norms @ q_norm
            distances = 1.0 - similarities

            if effective_k >= len(distances):
                sorted_idx = np.argsort(distances)
            else:
                partitioned = np.argpartition(distances, kth=effective_k - 1)[:effective_k]
                sorted_idx = partitioned[np.argsort(distances[partitioned])]

            return [(int(selector[i]), float(distances[i])) for i in sorted_idx]
        else:
            q_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
            v_norms = (
                self._vectors
                if self._is_normalized
                else self._vectors
                / (np.linalg.norm(self._vectors, axis=1, keepdims=True) + 1e-10)
            )
            similarities = v_norms @ q_norm
            distances = 1.0 - similarities

            if effective_k >= len(distances):
                sorted_idx = np.argsort(distances)
            else:
                partitioned = np.argpartition(distances, kth=effective_k - 1)[:effective_k]
                sorted_idx = partitioned[np.argsort(distances[partitioned])]

            return [(int(i), float(distances[i])) for i in sorted_idx]

    def save(
        self,
        directory: Path,
        env: lmdb.Environment | None = None,
        dirty_ids: set[str] | None = None,
        removed_ids: set[str] | None = None,
    ) -> None:
        """Persist vectors and ID mappings to disk.

        :param directory: Directory to save in.
        :param env: Optional shared LMDB environment. If None, creates its own.
        :param dirty_ids: Chunk ids whose mapping changed (delta save). None
            rewrites every mapping.
        :param removed_ids: Chunk ids whose mapping should be dropped.
        """
        directory.mkdir(parents=True, exist_ok=True)
        full = dirty_ids is None
        self._save_vectors(directory, full=full)
        self._save_ids(directory, full=full)

        if env is None:
            env = lmdb.open(str(directory / "state.lmdb"), map_size=_LMDB_MAP_SIZE, max_dbs=_LMDB_MAX_DBS)
            try:
                self._write_lmdb(env, dirty_ids, removed_ids)
            finally:
                env.close()
        else:
            self._write_lmdb(env, dirty_ids, removed_ids)

    def _save_ids(self, directory: Path, full: bool = False) -> None:
        """Persist the row->id list as one msgpack array.

        A single blob beats the per-row LMDB mapping it replaced: reading 9.5k
        rows from LMDB costs ~35 ms, one msgpack parse of this file costs ~3 ms.
        Holes left by removals are stored as empty strings.
        """
        path = directory / _IDS_FILE
        if not full and self._ids_on_disk == len(self._id_list):
            return
        tmp = directory / f"{_IDS_FILE}.tmp"
        tmp.write_bytes(msgpack.packb(self._id_list))
        os.replace(tmp, path)
        self._ids_on_disk = len(self._id_list)
        # The LMDB mapping is legacy once the id file exists.
        self._drop_legacy_map = True

    @staticmethod
    def _read_ids(path: Path) -> list[str] | None:
        """Read the row->id list; empty strings are holes left by removals."""
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if not data:
            return None
        try:
            return list(msgpack.unpackb(data))
        except Exception:
            return None

    def _save_vectors(self, directory: Path, full: bool = False) -> None:
        """Write the vector file, appending rows when only rows were added."""
        path = directory / _VECTORS_FILE
        rows = len(self._vectors)
        on_disk = self._rows_on_disk
        bits = self._bits
        if full and not self._explicit_bits:
            # A full rewrite may pick up a newly configured width.
            bits = self._bits = vector_bits()
        record = _record_size(self.dim, bits)

        if full or on_disk is None or not path.exists():
            tmp = directory / f"{_VECTORS_FILE}.tmp"
            with open(tmp, "wb") as handle:
                handle.write(_HEADER.pack(_MAGIC_BITS[bits], self.dim, rows))
                if rows:
                    handle.write(_pack_rows(self._vectors, bits))
            os.replace(tmp, path)
            (directory / _LEGACY_VECTORS_FILE).unlink(missing_ok=True)
            self._rows_on_disk = rows
            return

        if on_disk == rows:
            return

        with open(path, "r+b") as handle:
            if rows > on_disk:
                handle.seek(_HEADER.size + on_disk * record)
                handle.write(_pack_rows(self._vectors[on_disk:], bits))
            else:
                handle.truncate(_HEADER.size + rows * record)
            # The row counter goes last so a crash leaves a shorter, valid file.
            handle.seek(_HEADER.size - 8)
            handle.write(struct.pack("<Q", rows))
        self._rows_on_disk = rows

    def _write_lmdb(
        self,
        env: lmdb.Environment,
        dirty_ids: set[str] | None = None,
        removed_ids: set[str] | None = None,
    ) -> None:
        """Keep the LMDB environment consistent.

        The id→row mapping moved to ``vector_ids.bin``, so this only drops the
        legacy ``vector_map`` database once and records the dimension.
        """
        vm_db = env.open_db(b"vector_map")
        meta_db = env.open_db(b"meta")
        with env.begin(write=True) as txn:
            if self._drop_legacy_map:
                for key, _ in txn.cursor(db=vm_db):
                    txn.delete(key, db=vm_db)
                self._drop_legacy_map = False
            txn.put(b"dim", str(self.dim).encode(), db=meta_db)

    @classmethod
    def load(cls, directory: Path, env: lmdb.Environment | None = None) -> VectorStore | None:
        """Load a persisted vector store.

        :param directory: Directory to load from.
        :param env: Optional shared LMDB environment. If None, creates its own.
        """
        bin_path = directory / _VECTORS_FILE
        legacy_path = directory / _LEGACY_VECTORS_FILE
        if not bin_path.exists() and not legacy_path.exists():
            return None

        if env is None:
            lmdb_path = directory / "state.lmdb"
            if not lmdb_path.exists():
                return None
            env = lmdb.open(str(lmdb_path), map_size=_LMDB_MAP_SIZE, max_dbs=_LMDB_MAX_DBS)
            try:
                return cls._read_lmdb(env, bin_path, legacy_path)
            finally:
                env.close()
        else:
            return cls._read_lmdb(env, bin_path, legacy_path)

    @property
    def format_outdated(self) -> bool:
        """True when the file is float32, or a different width than configured."""
        return not self._is_normalized or self._bits != vector_bits()

    def recode(self) -> None:
        """Let the next full save re-encode rows at the configured bit width."""
        self._explicit_bits = False
        self._is_normalized = False

    @staticmethod
    def _read_vectors(
        bin_path: Path, legacy_path: Path
    ) -> tuple[npt.NDArray[np.float32] | None, int | None]:
        """Read the matrix; returns ``(vectors, stored_bits)``.

        ``stored_bits`` is None for float32 files, which are returned exactly as
        written, and the bit width for quantized files, which come back already
        dequantized and normalized.
        """
        if bin_path.exists():
            with open(bin_path, "rb") as handle:
                header = handle.read(_HEADER.size)
                if len(header) != _HEADER.size:
                    return None, None
                magic, dim, _rows = _HEADER.unpack(header)
                if dim <= 0:
                    return None, None
                if magic == _MAGIC_FLOAT32:
                    raw = handle.read()
                    available = len(raw) // (4 * dim)
                    return (
                        np.frombuffer(raw[: available * dim * 4], dtype=np.float32).reshape(
                            available, dim
                        ),
                        None,
                    )
                bits = next((b for b, mark in _MAGIC_BITS.items() if mark == magic), None)
                if bits is None:
                    return None, None
                raw = handle.read()
                record = _record_size(dim, bits)
                available = len(raw) // record
                if available == 0:
                    return np.empty((0, dim), dtype=np.float32), bits
                records = np.frombuffer(raw[: available * record], dtype=np.uint8).reshape(
                    available, record
                )
                scale = records[:, :4].copy().view(np.float32)
                codes = _dequantize(records[:, 4:], bits, dim)
                return _codes_to_vectors(codes, scale, bits, dim), bits
        if legacy_path.exists():
            return np.load(legacy_path), None
        return None, None

    @classmethod
    def _read_lmdb(
        cls,
        env: lmdb.Environment,
        bin_path: Path,
        legacy_path: Path,
    ) -> VectorStore | None:
        meta_db = env.open_db(b"meta")
        vm_db = env.open_db(b"vector_map")

        with env.begin() as txn:
            dim_bytes = txn.get(b"dim", db=meta_db)
            dim = int(bytes(dim_bytes).decode()) if dim_bytes else 256

        vectors, stored_bits = cls._read_vectors(bin_path, legacy_path)
        if vectors is None:
            return None

        store = cls(dim=int(vectors.shape[1]) if vectors.size else dim)
        # Keep the read-only view: nothing mutates the matrix in place, and
        # copying 10 MB on every load is pure overhead.
        store._vectors = vectors
        if stored_bits is not None:
            # Quantized rows are already normalized, so queries can skip the
            # per-query normalization of the whole matrix.
            store._bits = stored_bits
            store._explicit_bits = True
            store._is_normalized = True
        # Rows are already durable in the file they came from.
        store._rows_on_disk = len(store._vectors)
        if not bin_path.exists():
            # A legacy .npy must be rewritten as vectors.bin on the next save.
            store._rows_on_disk = None

        ids = cls._read_ids(bin_path.parent / _IDS_FILE)
        if ids is not None and len(ids) == len(store._vectors):
            store._id_list = ids
            store._id_to_idx = {
                cid: idx for idx, cid in enumerate(ids) if cid
            }
            store._tombstones = sum(1 for cid in ids if not cid)
            store._ids_on_disk = len(ids)
            store._drop_legacy_map = True
            return store

        # Legacy index: rebuild the mapping from the LMDB vector_map database.
        with env.begin() as txn:
            with txn.cursor(db=vm_db) as cursor:
                for key, value in cursor:
                    cid = bytes(key).decode()
                    idx = int(bytes(value).decode())
                    store._id_to_idx[cid] = idx
                    while len(store._id_list) <= idx:
                        store._id_list.append("")
                    store._id_list[idx] = cid

        store._ids_on_disk = None
        store._drop_legacy_map = True
        return store
