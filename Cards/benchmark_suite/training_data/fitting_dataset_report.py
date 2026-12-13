"""Inspect NPZ storage and sample its decoded feature representation."""

from collections import Counter, defaultdict
from math import prod
from zipfile import ZipFile

import numpy as np


FEATURES = ("entities", "relations", "actions", "arguments")


def member_sizes(paths):
    matrices = defaultdict(lambda: Counter())
    for path in paths:
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                matrices[entry.filename.removesuffix(".npy")].update(
                    compressed_bytes=entry.compress_size, decoded_npy_bytes=entry.file_size, shards=1)
    return dict(sorted(matrices.items()))


def integer_storage(array):
    low, high = int(array.min()), int(array.max())
    kinds = ("uint8", "uint16", "uint32", "uint64") if low >= 0 else ("int8", "int16", "int32", "int64")
    for dtype in kinds:
        bounds = np.iinfo(dtype)
        if bounds.min <= low <= high <= bounds.max:
            return dict(minimum=low, maximum=high, exact_dtype=dtype,
                        exact_bytes=array.size * np.dtype(dtype).itemsize)
    raise ValueError(f"Unsupported integer range {low}–{high}")


def half_precision(array):
    changed = negative_zeros = 0
    max_error = 0.
    flat = array.ravel()
    for start in range(0, flat.size, 262144):
        source = flat[start:start + 262144]
        with np.errstate(over="ignore", invalid="ignore"):
            restored = source.astype(np.float16).astype(array.dtype)
            error = np.abs(source - restored)
        changed += int(np.count_nonzero(source != restored))
        max_error = max(max_error, float(error.max()))
        negative_zeros += int(np.count_nonzero((source == 0) & np.signbit(source)))
    return dict(bytes=array.size * 2, changed_values=changed, max_absolute_error=max_error if np.isfinite(max_error) else None,
                negative_zeros=negative_zeros)


def row_dictionary(array):
    # Sample spread-out rows so even the largest shard uses bounded scratch.
    indexes = np.linspace(0, len(array) - 1, num=min(4096, len(array)), dtype=np.intp)
    sample = np.ascontiguousarray(array[indexes])
    row_bytes = sample.shape[1] * sample.itemsize
    unique = len(np.unique(sample.view(dtype=(np.void, row_bytes))))
    return dict(sample_rows=len(sample), distinct_rows=unique, dense_sample_bytes=sample.nbytes,
                dictionary_and_uint32_ids_bytes=unique * row_bytes + len(sample) * 4)


def array_shape(name, array, sizes):
    size = int(array.size)
    nonzero = int(np.count_nonzero(array))
    result = dict(shape=list(array.shape), dtype=str(array.dtype), payload_bytes=array.nbytes, values=size,
                  nonzero_values=nonzero, nonzero_density=nonzero / size if size else None, **sizes)
    if size and array.dtype.kind in "iu":
        result["narrow_integer"] = integer_storage(array)
    if size and array.dtype.kind == "f" and name in FEATURES and array.ndim == 2:
        columns = array.shape[1]
        index_bytes = 1 if columns <= 256 else 2 if columns <= 65536 else 4
        offset_bytes = 4 if nonzero <= (1 << 32) - 1 else 8
        result["csr"] = dict(estimated_bytes=nonzero * (array.itemsize + index_bytes) + (len(array) + 1) * offset_bytes,
                             column_index_bytes=index_bytes, row_offset_bytes=offset_bytes)
        result["half_precision"] = half_precision(array)
        result["row_dictionary_sample"] = row_dictionary(array)
    return result


def ragged_padding(arrays):
    result = {}
    for name in FEATURES:
        if name not in arrays or not len(arrays[name + "_offsets"]):
            continue
        counts = np.diff(arrays[name + "_offsets"])
        if not len(counts):
            continue
        actual = len(arrays[name])
        capacity = int(counts.max()) * len(counts)
        width = arrays[name].shape[1] * arrays[name].itemsize
        index = arrays[name + "_index"]
        row_bytes = width + index.shape[1] * index.itemsize
        result[name] = dict(positions=len(counts), stored_rows=actual, rows_if_padded_to_shard_max=capacity,
                            stored_padding_rows=actual - int(counts.sum()),
                            extra_bytes_if_shard_max_padded=(capacity - actual) * row_bytes,
                            stored_offset_bytes=arrays[name + "_offsets"].nbytes)
    return result


def semantic_usage(arrays, bundles, bundle_rows):
    histogram = np.zeros(len(bundles), dtype=np.int64)
    for name, column in (("entities", 1), ("actions", 1), ("arguments", 3)):
        if name + "_index" in arrays:
            histogram += np.bincount(arrays[name + "_index"][:, column], minlength=len(bundles))
    used = np.flatnonzero(histogram)
    rows = int(histogram @ bundle_rows)
    width = next((len(row) for bundle in bundles for row in bundle), 0)
    unique = len({row for i in used for row in bundles[i]})
    return dict(bundle_references=int(histogram.sum()), distinct_bundles=len(used), logical_semantic_rows=rows,
                distinct_semantic_rows=unique, repeated_semantic_rows=rows - unique,
                expanded_float64_payload_bytes=rows * width * 8, distinct_float64_payload_bytes=unique * width * 8)


def summarize_samples(samples):
    totals = defaultdict(Counter)
    for sample in samples:
        for name, array in sample["arrays"].items():
            total = totals[name]
            for field in ("payload_bytes", "values", "nonzero_values"):
                total[field] += array[field]
            if "csr" in array:
                total["csr_estimated_bytes"] += array["csr"]["estimated_bytes"]
                total["half_precision_bytes"] += array["half_precision"]["bytes"]
                total["half_changed_values"] += array["half_precision"]["changed_values"]
    return {name: dict(total, nonzero_density=total["nonzero_values"] / total["values"] if total["values"] else None)
            for name, total in sorted(totals.items())}


def inspect_dataset(directory, native, bundles, sample_count, seed, measured_memory):
    from fitting_storage import EncodedRows

    rng = np.random.default_rng(seed)
    bundle_rows = np.asarray(list(map(len, bundles)), dtype=np.int64)
    results = {}
    for split in ("train", "validation"):
        paths = sorted(directory.glob(f"{split}-*.npz"))
        if not paths:
            continue
        sizes = member_sizes(paths)
        samples = []
        for index in sorted(rng.permutation(len(paths))[:sample_count]):
            path = paths[index]
            arrays, decode = measured_memory(native.decoded_shard, path)
            feature_bytes = sum(array.nbytes for array in arrays.values())
            seconds = decode["wall_seconds"]
            decode.update(decoded_payload_bytes=feature_bytes,
                          decoded_mib_per_second=feature_bytes / (seconds * 2**20) if seconds else None)
            own_sizes = member_sizes([path])
            sample_arrays = {}
            for key, array in arrays.items():
                if isinstance(array, EncodedRows):
                    members = [entry for name, entry in own_sizes.items() if name.startswith(key + "__encoded_")]
                    storage = {field: sum(member[field] for member in members)
                               for field in ("compressed_bytes", "decoded_npy_bytes")}
                    sample_arrays[key] = dict(array_shape(key, array[:], storage), encoded_payload_bytes=array.nbytes)
                else:
                    sample_arrays[key] = array_shape(key, array, own_sizes[key])
            samples.append(dict(shard=path.name, arrays=sample_arrays,
                                padding=ragged_padding(arrays), semantics=semantic_usage(arrays, bundles, bundle_rows),
                                decoding=decode))
            del arrays
        results[split] = dict(shards=len(paths), file_bytes=sum(path.stat().st_size for path in paths),
                              decoded_npy_bytes=sum(array["decoded_npy_bytes"] for array in sizes.values()),
                              arrays=sizes, samples=samples, sampled_array_totals=summarize_samples(samples))
    if not results:
        raise ValueError(f"No training or validation NPZ shards in {directory}")
    return results
