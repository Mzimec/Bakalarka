"""Migrate a P1.1 Schema 5 export to the opt-in staged card-choice layout.

Only flag 32 changes. The model weights have not been trained for these features.
Run benchmark_strict_neural.py with --compound-model to measure coverage.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import struct

from benchmark_encoder_coverage import coverage_export, SKIP_UNTAP_FLAG

COMPOUND_MOVE_FLAG = 32


def compound_export(payload: bytes) -> bytes:
    if len(payload) < 16:
        raise ValueError("Truncated model header")
    flags = struct.unpack_from("<I", payload, 12)[0]
    if not flags & SKIP_UNTAP_FLAG or flags & ~31:
        raise ValueError("Expected the exact P1.1 coverage layout, without compound features")
    # Reuse the complete existing portable Schema 5 header validator.
    legacy = bytearray(payload)
    struct.pack_into("<I", legacy, 12, flags & ~SKIP_UNTAP_FLAG)
    if coverage_export(bytes(legacy)) != payload:
        raise ValueError("Invalid P1.1 coverage export")
    output = bytearray(payload)
    struct.pack_into("<I", output, 12, flags | COMPOUND_MOVE_FLAG)
    return bytes(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="P1.1 coverage export")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = args.model.read_bytes()
    output = compound_export(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(output)
    print(f"Compound coverage-only export: {args.output}\n"
          f"Source SHA256: {sha256(payload).hexdigest()}\n"
          f"Export SHA256: {sha256(output).hexdigest()}")


if __name__ == "__main__":
    main()
