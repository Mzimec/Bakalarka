"""Python tools for checking and generating data for a separate C++ checkout."""

from os import environ
from pathlib import Path


def generated_catalog_dir() -> Path:
    """Return the generated catalog directory in the configured C++ checkout."""
    native_dir = environ.get("CARDS_NATIVE_DIR")
    if not native_dir:
        raise RuntimeError("Set CARDS_NATIVE_DIR to Cards/native in the C++ checkout.")
    generated = Path(native_dir).resolve() / "generated"
    if not generated.is_dir():
        raise RuntimeError(f"Native catalog directory not found: {generated}")
    return generated
