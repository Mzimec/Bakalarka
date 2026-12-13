"""Reversible storage for float32 graph feature rows, indexed by position slices."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np


CODECS = ("csr", "dictionary", "sparse-dictionary")
FEATURES = ("entities", "relations", "actions", "arguments")


def smallest_unsigned(max_value):
    for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
        if max_value <= np.iinfo(dtype).max:
            return dtype
    raise ValueError(f"Index is too large: {max_value}")


def sparse_rows(matrix):
    # Compare bits so negative zero and every float32 value round-trip.
    row, col = np.nonzero(matrix.view(np.uint32))
    values = matrix[row, col]
    counts = np.bincount(row, minlength=len(matrix))
    offsets = np.empty(len(counts) + 1, dtype=smallest_unsigned(len(values)))
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return dict(values=values, offsets=offsets,
                columns=col.astype(smallest_unsigned(matrix.shape[1] - 1), copy=False))


def encode_rows(matrix, codec):
    if codec not in CODECS or matrix.dtype != np.float32 or matrix.ndim != 2 or not matrix.shape[1]:
        raise ValueError("Expected float32 graph rows and a supported codec")
    matrix = np.ascontiguousarray(matrix)
    encoded = {"shape": np.asarray(matrix.shape, dtype=np.int64)}
    if codec != "csr":
        keys = matrix.view((np.void, matrix.shape[1] * matrix.itemsize)).ravel()
        distinct, inverse = np.unique(keys, return_inverse=True)
        matrix = distinct.view(np.float32).reshape(-1, matrix.shape[1])
        encoded["ids"] = inverse.astype(smallest_unsigned(len(matrix) - 1), copy=False)
    if codec == "dictionary":
        encoded["rows"] = matrix
    else:
        encoded.update(sparse_rows(matrix))
    return encoded


@dataclass(frozen=True)
class EncodedRows:
    parts: dict
    itemsize = np.dtype(np.float32).itemsize

    def __post_init__(self):
        size = self.parts["shape"]
        if size.shape != (2,) or size.dtype.kind not in "iu" or size[0] < 0 or size[1] < 1:
            raise ValueError("Malformed encoded matrix shape")
        count, width = self.shape
        if "rows" in self.parts:
            rows = self.parts["rows"]
            if rows.ndim != 2 or rows.shape[1] != width or rows.dtype != np.float32 or "ids" not in self.parts:
                raise ValueError("Malformed feature dictionary")
            stored = len(rows)
        else:
            values, cols, bounds = (self.parts[name] for name in ("values", "columns", "offsets"))
            if (values.dtype != np.float32 or values.ndim != 1 or cols.shape != values.shape or cols.dtype.kind != "u"
                    or np.any(cols >= width) or bounds.ndim != 1 or bounds.dtype.kind != "u" or not len(bounds)
                    or bounds[0] != 0 or bounds[-1] != len(cols) or np.any(bounds[1:] < bounds[:-1])):
                raise ValueError("Malformed sparse feature rows")
            ordered = cols[1:] > cols[:-1]
            row_starts = bounds[1:-1]
            row_starts = row_starts[(row_starts > 0) & (row_starts < len(cols))].astype(np.intp, copy=False)
            ordered[row_starts - 1] = True
            if not np.all(ordered):
                raise ValueError("Sparse feature columns must be distinct and ordered within each row")
            stored = len(bounds) - 1
        ids = self.parts.get("ids")
        if ids is None:
            if stored != count:
                raise ValueError("Sparse row count differs from the original matrix")
        elif ids.dtype.kind != "u" or ids.shape != (count,) or np.any(ids >= stored):
            raise ValueError("Malformed feature dictionary indexes")

    @property
    def shape(self):
        return tuple(map(int, self.parts["shape"]))

    @property
    def nbytes(self):
        return sum(array.nbytes for array in self.parts.values())

    def __len__(self):
        return self.shape[0]

    def finite(self):
        values = self.parts["rows"] if "rows" in self.parts else self.parts["values"]
        return np.isfinite(values).all()

    def _expand_rows(self, indexes):
        bounds = self.parts["offsets"]
        starts = bounds[indexes].astype(np.intp, copy=False)
        counts = bounds[indexes + 1].astype(np.intp, copy=False) - starts
        ends = np.cumsum(counts)
        offsets = np.repeat(starts - (ends - counts), counts) + np.arange(int(ends[-1]) if len(ends) else 0)
        result = np.zeros((len(indexes), self.shape[1]), dtype=np.float32)
        result[np.repeat(np.arange(len(indexes)), counts), self.parts["columns"][offsets]] = self.parts["values"][offsets]
        return result

    def __getitem__(self, selection):
        if not isinstance(selection, slice):
            raise TypeError("Encoded features are read by row slice")
        ids = self.parts.get("ids")
        if ids is None:
            return self._expand_rows(np.arange(*selection.indices(len(self)), dtype=np.intp))
        if "rows" in self.parts:
            return self.parts["rows"][ids[selection]]
        unique, inverse = np.unique(ids[selection], return_inverse=True)
        return self._expand_rows(unique.astype(np.intp, copy=False))[inverse]


def stored_features(arrays, codec):
    result = dict(arrays)
    for name in FEATURES:
        if name in result:
            parts = encode_rows(result.pop(name), codec)
            result.update({f"{name}__encoded_{field}": value for field, value in parts.items()})
    return result


def open_features(arrays):
    for name in FEATURES:
        prefix = f"{name}__encoded_"
        parts = {key: key.removeprefix(prefix) for key in arrays if key.startswith(prefix)}
        if parts:
            if name in arrays:
                raise ValueError(f"Conflicting feature encodings for {name}")
            arrays[name] = EncodedRows({field: arrays.pop(key) for key, field in parts.items()})
    return arrays


def source_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if any("__encoded_" in name for name in arrays):
        raise ValueError(f"{path} already holds encoded feature rows")
    return arrays


def save_shard(path, data):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)


def verify_features(source, encoded):
    for name in FEATURES:
        if name not in source:
            continue
        expected, observed = source[name], encoded[name]
        for start in range(0, len(expected), 4096):
            part = slice(start, start + 4096)
            if not np.array_equal(expected[part].view(np.uint32), observed[part].view(np.uint32)):
                raise ValueError(f"Float32 feature bits changed during encoding of {name}")


def convert_dataset(source, output, codec, *, verify=False, resume=False):
    """Write a separate lossless archive and retain the original game identity."""
    manifest = source / "dataset.json"
    identity = sha256(manifest.read_bytes()).hexdigest()
    provenance = dict(codec=codec, source=str(source.resolve()), dataset_sha256=identity, verified=verify)
    if output.exists():
        if resume:
            stored = json.loads((output / "feature-storage.json").read_text(encoding="utf-8"))
            if {key: stored[key] for key in provenance} == provenance:
                return stored
        raise FileExistsError(f"Choose a fresh output directory for {output}")

    splits = {split: sorted(source.glob(f"{split}-*.npz")) for split in ("train", "validation")}
    if not any(splits.values()):
        raise ValueError(f"No fitting shards in {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    wall, cpu = perf_counter(), process_time()
    with TemporaryDirectory(prefix="encode-fitting-", dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        totals = {}
        for split, paths in splits.items():
            stats = dict(shards=len(paths), source_file_bytes=0, source_payload_bytes=0,
                         encoded_file_bytes=0, encoded_payload_bytes=0)
            for path in paths:
                arrays = source_arrays(path)
                encoded = stored_features(arrays, codec)
                if verify:
                    verify_features(arrays, open_features(encoded.copy()))
                destination = stage / path.name
                save_shard(destination, encoded)
                stats["source_file_bytes"] += path.stat().st_size
                stats["source_payload_bytes"] += sum(array.nbytes for array in arrays.values())
                stats["encoded_file_bytes"] += destination.stat().st_size
                stats["encoded_payload_bytes"] += sum(array.nbytes for array in encoded.values())
                del arrays, encoded
            totals[split] = stats
        for name in ("dataset.json", "collection.json"):
            metadata = source / name
            if metadata.exists():
                copyfile(metadata, stage / name)
        report = dict(**provenance, splits=totals, wall_seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu)
        (stage / "feature-storage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        # Rename only after every shard and the sidecar have been written.
        stage.rename(output)
    return report
